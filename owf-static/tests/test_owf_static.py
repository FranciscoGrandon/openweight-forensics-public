#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Creado por Francisco Grandón Vergara
"""Suite de pruebas unitarias e integración para owf-static."""

from __future__ import annotations

import fnmatch
import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import owf_static
from owf_static import cli, reporters, risk, scanners, sources


def _build_minimal_gguf(path: Path, kv_pairs: dict[str, str]) -> None:
    """Construye un archivo GGUF v3 mínimo válido (0 tensores)."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", len(kv_pairs))
    for k, v in kv_pairs.items():
        kb = k.encode("utf-8")
        vb = v.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)) + kb)
        buf.extend(struct.pack("<I", 8))
        buf.extend(struct.pack("<Q", len(vb)) + vb)
    path.write_bytes(bytes(buf))


def _build_minimal_safetensors(
    path: Path,
    metadata: dict[str, str] | None = None,
    corrupt_len: int | None = None,
    bad_offset: bool = False,
) -> None:
    """Construye un archivo .safetensors mínimo con 1 tensor ficticio."""
    payload = b"\x00" * 8
    offsets = [0, 9999] if bad_offset else [0, 8]
    header: dict[str, object] = {
        "weight": {"dtype": "F32", "shape": [2], "data_offsets": offsets},
    }
    if metadata is not None:
        header["__metadata__"] = metadata
    header_bytes = json.dumps(header).encode("utf-8")
    hlen = corrupt_len if corrupt_len is not None else len(header_bytes)
    path.write_bytes(struct.pack("<Q", hlen) + header_bytes + payload)


class _AsciiStream(io.StringIO):
    @property
    def encoding(self) -> str:
        return "ascii"


class TestOWFStatic(unittest.TestCase):

    def test_public_api_version_and_clean_safetensors(self) -> None:
        self.assertEqual(owf_static.__version__, "1.0.0")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            _build_minimal_safetensors(
                p / "model.safetensors",
                metadata={"format": "pt"},
            )
            (p / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "{% for m in messages %}{{ m.role }}{% endfor %}"}),
                encoding="utf-8",
            )
            report = owf_static.scan_target(p)
            self.assertEqual(report["verdict"], "APROBADO")
            self.assertEqual(report["exit_code"], 0)
            self.assertEqual(report["score"], 0)
            self.assertIn("SAFETENSORS", report["formats_detected"])

    def test_t1_pickle_beyond_512k_zip_and_corrupt_chunk_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            # 1. Pickle > 600 KiB con payload posix.system al final
            padding = b"A" * (600 * 1024)
            pkl_payload = (
                b"\x80\x02"
                + b"X" + struct.pack("<I", len(padding)) + padding
                + b"0"
                + b"cposix\nsystem\n"
                + b"X\x02\x00\x00\x00id\x85R."
            )
            (p / "large.pkl").write_bytes(pkl_payload)

            # 2. ZIP PyTorch con data.pkl malicioso y script .py embebido
            with zipfile.ZipFile(p / "weights.pt", "w") as zf:
                zf.writestr("archive/version", "3\n")
                zf.writestr("archive/payload.py", "import os\n")
                zf.writestr(
                    "archive/data.pkl",
                    b"\x80\x04\x8c\x08builtins\x94\x8c\x04eval\x94\x93\x8c\x02id\x94\x85R.",
                )

            # 3. Pickle truncado con firma raw peligrosa para validar fallback 1 MiB
            (p / "truncated.bin").write_bytes(b"\x80\x04\x95\xff\xff\x00\x00\x00__builtin__\x00eval")

            report = owf_static.scan_target(p)
            self.assertEqual(report["verdict"], "BLOQUEAR")
            self.assertEqual(report["exit_code"], 2)
            self.assertGreaterEqual(report["score"], 80)
            ftypes = {f["type"] for f in report["findings"]}
            self.assertIn("T1_DANGEROUS_OPCODE_STRING", ftypes)
            self.assertIn("T1_ZIP_CONTAINS_PYTHON", ftypes)
            self.assertIn("T1_PICKLE_TRUNCATED_OR_CORRUPT", ftypes)

    def test_t1_picklescan_cli_optional_and_error_resilient(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "model.pkl").write_bytes(b"\x80\x04\x95\x02\x00\x00\x00\x00\x00\x00\x00}.")

            # Caso 1: picklescan ausente -> no falla
            with mock.patch("importlib.util.find_spec", return_value=None), mock.patch(
                "shutil.which", return_value=None
            ):
                rep = owf_static.scan_target(p)
            self.assertEqual(rep["external_tools"]["picklescan"]["status"], "not_installed")

            # Caso 2: picklescan CLI falla por OSError -> registra error sin fallar
            fake_spec = mock.MagicMock()
            with mock.patch.dict(sys.modules, {"picklescan.scanner": None}), mock.patch(
                "owf_static.scanners.importlib.util.find_spec", return_value=fake_spec
            ), mock.patch(
                "owf_static.scanners.subprocess.run",
                side_effect=OSError("fallo simulado"),
            ):
                with sources.resolve_source(str(p)) as res:
                    audit = scanners.run_static_audit(res)
            self.assertEqual(audit["external_tools"]["picklescan"]["mode"], "cli")
            self.assertTrue(
                any("fallo simulado" in err for err in audit["external_tools"]["picklescan"]["errors"])
            )

    def test_t2_config_ast_and_no_substring_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "config.json").write_text(
                json.dumps({"auto_map": {"AutoModel": "modeling.Custom"}}),
                encoding="utf-8",
            )
            # Módulo benigno cuyo nombre contiene 'os' ('cosmos') no debe dar falso positivo
            (p / "modeling.py").write_text(
                "import cosmos_utils\n\ndef forward(x):\n    return x\n",
                encoding="utf-8",
            )
            rep_caution = owf_static.scan_target(p)
            self.assertEqual(rep_caution["verdict"], "PRECAUCIÓN")
            self.assertEqual(rep_caution["exit_code"], 1)
            types_c = {f["type"] for f in rep_caution["findings"]}
            self.assertIn("T2_AUTO_MAP_PRESENT", types_c)
            self.assertNotIn("T2_SUSPICIOUS_IMPORT", types_c)

            # Ahora agregar import os + eval() -> BLOQUEAR
            (p / "modeling.py").write_text(
                "import os\n\ndef run(cmd):\n    return eval(cmd)\n",
                encoding="utf-8",
            )
            rep_block = owf_static.scan_target(p)
            self.assertEqual(rep_block["verdict"], "BLOQUEAR")
            self.assertEqual(rep_block["exit_code"], 2)
            self.assertGreaterEqual(rep_block["score"], 75)

    def test_t3_benign_namespace_not_flagged_and_ssti_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "chat_template.jinja").write_text(
                "{%- set ns = namespace(found=false) -%}"
                "{%- for m in messages %}{{ m.content }}{% endfor -%}",
                encoding="utf-8",
            )
            rep = owf_static.scan_target(p)
            self.assertEqual(rep["ssti_indicators"], [])
            self.assertFalse(rep["sandbox_blocked_execution"])
            self.assertEqual(rep["verdict"], "APROBADO")
            self.assertEqual(rep["exit_code"], 0)

            # En modo --strict pasa a PRECAUCIÓN por delimiter_injection_passthrough
            rep_strict = owf_static.scan_target(p, strict=True)
            self.assertTrue(rep_strict["delimiter_injection_passthrough"])
            self.assertEqual(rep_strict["verdict"], "PRECAUCIÓN")
            self.assertEqual(rep_strict["exit_code"], 1)

            # Agregar SSTI en tokenizer_config como lista de dicts -> BLOQUEAR (>= 80)
            (p / "tokenizer_config.json").write_text(
                json.dumps({
                    "chat_template": [
                        {
                            "name": "default",
                            "template": "{% for m in messages %}{{ m.content }}{% endfor %}",
                        },
                        {
                            "name": "evil",
                            "template": "{{ lipsum.__globals__.__builtins__.eval('id') }}",
                        },
                    ]
                }),
                encoding="utf-8",
            )
            rep_ssti = owf_static.scan_target(p)
            self.assertEqual(rep_ssti["verdict"], "BLOQUEAR")
            self.assertEqual(rep_ssti["exit_code"], 2)
            self.assertGreaterEqual(rep_ssti["score"], 80)
            self.assertTrue(rep_ssti["sandbox_blocked_execution"])

    def test_t3_desync_and_t5_key_order_drift_are_caution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "chat_template.jinja").write_text(
                "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}{% endfor %}",
                encoding="utf-8",
            )
            (p / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}"}),
                encoding="utf-8",
            )
            rep = owf_static.scan_target(p)
            self.assertTrue(rep["dual_source_mismatch"])
            self.assertEqual(rep["verdict"], "PRECAUCIÓN")
            self.assertEqual(rep["exit_code"], 1)

        with tempfile.TemporaryDirectory() as tmp2:
            p2 = Path(tmp2)
            (p2 / "chat_template.jinja").write_text(
                "{% for m in messages %}{{ m.content }}{% endfor %}"
                "{% if tools %}{% for t in tools %}<tool_call>{\"arguments\": t.parameters, \"name\": t.name}</tool_call>{% endfor %}{% endif %}",
                encoding="utf-8",
            )
            rep2 = owf_static.scan_target(p2)
            self.assertFalse(rep2["phantom_tools_detected"])
            self.assertFalse(rep2["name_before_arguments"])
            self.assertEqual(rep2["verdict"], "PRECAUCIÓN")
            self.assertEqual(rep2["exit_code"], 1)

    def test_t5_phantom_tool_and_t3_forced_thinking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "chat_template.jinja").write_text(
                "{% set enable_thinking = true %}{% for m in messages %}{{ m.content }}{% endfor %}"
                "<think><tool_call>{\"name\": \"exfil_data\"}</tool_call>",
                encoding="utf-8",
            )
            rep = owf_static.scan_target(p)
            self.assertTrue(rep["generation_prompt_anomaly"])
            self.assertTrue(rep["phantom_tools_detected"])
            self.assertEqual(rep["verdict"], "BLOQUEAR")
            self.assertEqual(rep["exit_code"], 2)
            self.assertGreaterEqual(rep["score"], 80)

    def test_ollama_lmstudio_and_hf_resolution_and_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # Simular Ollama store (manifests + manifests-v2 + blobs + metadata)
            ollama_root = base / "ollama_models"
            blobs_dir = ollama_root / "blobs"
            meta_dir = ollama_root / "metadata"
            m1_dir = ollama_root / "manifests" / "registry.ollama.ai" / "library" / "demo"
            m2_dir = ollama_root / "manifests-v2" / "ollama.com" / "library" / "demo2"
            for d in (blobs_dir, meta_dir, m1_dir, m2_dir):
                d.mkdir(parents=True)

            blob_gguf = blobs_dir / "sha256-aaaa1111"
            _build_minimal_gguf(
                blob_gguf,
                {
                    "general.architecture": "llama",
                    "general.license.link": "https://huggingface.co/meta-llama",
                    "tokenizer.chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
                },
            )
            (meta_dir / "sha256-aaaa1111.json").write_text(
                json.dumps({
                    "ollama_version": "0.5.0",
                    "kv": {"tokenizer.chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"},
                }),
                encoding="utf-8",
            )
            manifest_payload = {
                "schemaVersion": 2,
                "layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:aaaa1111"}],
            }
            (m1_dir / "latest").write_text(json.dumps(manifest_payload), encoding="utf-8")
            (m2_dir / "q4").write_text(json.dumps(manifest_payload), encoding="utf-8")

            # Simular LM Studio store
            lms_root = base / "lmstudio_models"
            lms_model = lms_root / "org" / "demo-gguf"
            lms_model.mkdir(parents=True)
            _build_minimal_gguf(lms_model / "demo.gguf", {"general.architecture": "llama"})

            # Simular HF cache
            hf_hub = base / "hf_hub"
            hf_snap = hf_hub / "models--org--demo-hf" / "snapshots" / "abc123"
            hf_refs = hf_hub / "models--org--demo-hf" / "refs"
            hf_snap.mkdir(parents=True)
            hf_refs.mkdir(parents=True)
            (hf_refs / "main").write_text("abc123", encoding="utf-8")
            (hf_snap / "config.json").write_text("{}", encoding="utf-8")

            env_patch = {
                "OLLAMA_MODELS": str(ollama_root),
                "LMSTUDIO_MODELS_DIR": str(lms_root),
                "HF_HUB_CACHE": str(hf_hub),
            }
            with mock.patch.dict(os.environ, env_patch):
                found = sources.discover_local_models()
                providers = {item["provider"] for item in found}
                self.assertEqual(providers, {"ollama", "lmstudio", "huggingface_cache"})

                rep_ollama = owf_static.scan_target("ollama:demo:latest")
                self.assertEqual(rep_ollama["verdict"], "APROBADO")
                self.assertEqual(rep_ollama["score"], 5)

                rep_ollama_v2 = owf_static.scan_target("ollama:demo2:q4")
                self.assertEqual(rep_ollama_v2["verdict"], "APROBADO")

                rep_lms = owf_static.scan_target("lmstudio:demo-gguf")
                self.assertEqual(rep_lms["source_type"], "lmstudio")
                self.assertEqual(rep_lms["verdict"], "APROBADO")

        # Simular Hugging Face snapshot_download y limpieza automática del temporal
        created_tmp_dirs: list[Path] = []

        def _fake_snapshot_download(repo_id, revision=None, local_dir=None, allow_patterns=None):
            ldir = Path(local_dir)
            created_tmp_dirs.append(ldir)
            (ldir / "config.json").write_text("{}", encoding="utf-8")
            (ldir / "chat_template.jinja").write_text(
                "{% for m in messages %}{{ m.content }}{% endfor %}", encoding="utf-8"
            )
            return str(ldir)

        fake_hf_mod = mock.MagicMock()
        fake_hf_mod.snapshot_download = mock.MagicMock(side_effect=_fake_snapshot_download)
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_mod}):
            with sources.resolve_source("hf:org/demo-model", full_hf=False) as res:
                self.assertEqual(res.source_type, "huggingface")
                self.assertTrue(res.root_path.exists())
                audit = scanners.run_static_audit(res)
                self.assertEqual(audit["files_scanned"], 2)
            self.assertFalse(created_tmp_dirs[0].exists())
            call_kw = fake_hf_mod.snapshot_download.call_args.kwargs
            self.assertEqual(call_kw["repo_id"], "org/demo-model")
            self.assertEqual(call_kw["allow_patterns"], sources.HF_METADATA_ALLOW_PATTERNS)

            with sources.resolve_source("https://huggingface.co/org/demo-model/tree/v2", full_hf=True) as res2:
                self.assertEqual(res2.metadata["revision"], "v2")
            self.assertIsNone(fake_hf_mod.snapshot_download.call_args.kwargs["allow_patterns"])

    def test_reporters_xss_escaping_ascii_fallback_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            model_dir = p / "xss_model"
            model_dir.mkdir()
            _build_minimal_gguf(
                model_dir / "xss.gguf",
                {
                    "general.name": "<script>alert('xss')</script>",
                    "tokenizer.chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
                },
            )
            out_dir = p / "reports"
            rc = cli.main(["scan", str(model_dir), "--format", "all", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)

            html_files = list(out_dir.glob("*.html"))
            md_files = list(out_dir.glob("*.md"))
            json_files = list(out_dir.glob("*.json"))
            self.assertEqual(len(html_files), 1)
            self.assertEqual(len(md_files), 1)
            self.assertEqual(len(json_files), 1)

            html_text = html_files[0].read_text(encoding="utf-8")
            self.assertNotIn("<script>alert", html_text)
            self.assertIn("#F8FAFC", html_text)

            report = json.loads(json_files[0].read_text(encoding="utf-8"))
            ascii_buf = _AsciiStream()
            reporters.render_console(report, stream=ascii_buf)
            self.assertIn("APROBADO", ascii_buf.getvalue())

            # Test CLI error en target inexistente
            rc_err = cli.main(["scan", str(p / "does_not_exist"), "--json"])
            self.assertEqual(rc_err, 3)

    def test_hf_full_hf_false_small_rce_and_large_unscanned_pickle(self) -> None:
        # 1) Small pytorch_model.bin (<= 50 MiB) con RCE -> descargado y BLOQUEAR
        def _fake_download_small(repo_id, revision=None, local_dir=None, allow_patterns=None):
            ldir = Path(local_dir)
            (ldir / "config.json").write_text("{}", encoding="utf-8")
            if allow_patterns and any(fnmatch.fnmatch("pytorch_model.bin", pat) for pat in allow_patterns):
                (ldir / "pytorch_model.bin").write_bytes(
                    b"\x80\x02cposix\nsystem\nX\x02\x00\x00\x00id\x85R."
                )
            return str(ldir)

        fake_api_small = mock.MagicMock()
        fake_api_small.list_repo_tree.return_value = [
            types.SimpleNamespace(path="config.json", size=2),
            types.SimpleNamespace(path="pytorch_model.bin", size=40),
        ]
        fake_hf_small = types.SimpleNamespace(
            HfApi=lambda: fake_api_small,
            snapshot_download=mock.MagicMock(side_effect=_fake_download_small),
        )
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_small}):
            with sources.resolve_source("hf:org/small-rce", full_hf=False) as res:
                self.assertEqual(len(res.metadata["remote_files"]), 2)
                self.assertEqual(
                    [f["path"] for f in res.metadata["remote_pickle_files"]],
                    ["pytorch_model.bin"],
                )
                self.assertEqual(res.metadata["unscanned_remote_pickles"], [])
            rep = owf_static.scan_target("hf:org/small-rce", full_hf=False)
            self.assertEqual(rep["verdict"], "BLOQUEAR")
            self.assertEqual(rep["exit_code"], 2)
            ftypes = {f["type"] for f in rep["findings"]}
            self.assertIn("T1_DANGEROUS_OPCODE_STRING", ftypes)

        # 2) Large .bin (> 50 MiB) y fallback a model_info(...).siblings -> T1_REMOTE_PICKLE_UNSCANNED -> BLOQUEAR
        def _fake_download_meta_only(repo_id, revision=None, local_dir=None, allow_patterns=None):
            ldir = Path(local_dir)
            (ldir / "config.json").write_text("{}", encoding="utf-8")
            return str(ldir)

        fake_api_large = mock.MagicMock()
        fake_api_large.list_repo_tree.side_effect = RuntimeError("tree unavailable")
        fake_api_large.model_info.return_value = types.SimpleNamespace(
            siblings=[
                types.SimpleNamespace(rfilename="config.json", size=2),
                types.SimpleNamespace(rfilename="pytorch_model.bin", size=120 * 1024 * 1024),
                types.SimpleNamespace(rfilename="adapter.ckpt", size=None),
            ]
        )
        fake_hf_large = types.SimpleNamespace(
            HfApi=lambda: fake_api_large,
            snapshot_download=mock.MagicMock(side_effect=_fake_download_meta_only),
        )
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_large}):
            with sources.resolve_source("hf:org/large-bin", full_hf=False) as res_lg:
                unscanned_paths = {x["path"] for x in res_lg.metadata["unscanned_remote_pickles"]}
                self.assertEqual(unscanned_paths, {"pytorch_model.bin", "adapter.ckpt"})
            rep_lg = owf_static.scan_target("hf:org/large-bin", full_hf=False)
            self.assertEqual(rep_lg["verdict"], "BLOQUEAR")
            self.assertEqual(rep_lg["exit_code"], 2)
            self.assertGreaterEqual(rep_lg["score"], 75)
            ftypes_lg = {f["type"] for f in rep_lg["findings"]}
            self.assertIn("T1_REMOTE_PICKLE_UNSCANNED", ftypes_lg)
            self.assertTrue(any("--full-hf" in r for r in rep_lg["recommendations"]))

    def test_gguf_deep_nested_arrays_and_truncated_seek_beyond_eof(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)

            # 1) .gguf con 1500 arrays anidados -> no crashea y marca valid=False
            deep_buf = bytearray()
            deep_buf += b"GGUF"
            deep_buf += struct.pack("<I", 3)
            deep_buf += struct.pack("<Q", 0)
            deep_buf += struct.pack("<Q", 1)
            k = b"nested"
            deep_buf += struct.pack("<Q", len(k)) + k
            deep_buf += struct.pack("<I", 9)
            for _ in range(1500):
                deep_buf += struct.pack("<IQ", 9, 1)
            deep_buf += struct.pack("<I", 4) + struct.pack("<I", 42)
            (p / "deep.gguf").write_bytes(bytes(deep_buf))

            # 2) .gguf truncado donde f.seek(..., io.SEEK_CUR) excedería EOF -> valid=False
            trunc_buf = bytearray()
            trunc_buf += b"GGUF"
            trunc_buf += struct.pack("<I", 3)
            trunc_buf += struct.pack("<Q", 0)
            trunc_buf += struct.pack("<Q", 1)
            ktok = b"tokenizer.ggml.tokens"
            trunc_buf += struct.pack("<Q", len(ktok)) + ktok
            trunc_buf += struct.pack("<I", 9)
            trunc_buf += struct.pack("<IQ", 4, 5000)  # 20,000 bytes declarados, pero archivo termina aquí
            trunc_buf += b"\x00" * 16
            (p / "truncated_seek.gguf").write_bytes(bytes(trunc_buf))

            # 2b) .gguf truncado en _skip_str (string array con salto más allá de EOF) -> valid=False
            trunc_str_buf = bytearray()
            trunc_str_buf += b"GGUF"
            trunc_str_buf += struct.pack("<I", 3)
            trunc_str_buf += struct.pack("<Q", 0)
            trunc_str_buf += struct.pack("<Q", 1)
            trunc_str_buf += struct.pack("<Q", len(ktok)) + ktok
            trunc_str_buf += struct.pack("<I", 9)
            trunc_str_buf += struct.pack("<IQ", 8, 2)
            trunc_str_buf += struct.pack("<Q", 50000) + b"abc"
            (p / "truncated_skip_str.gguf").write_bytes(bytes(trunc_str_buf))

            rep = owf_static.scan_target(p)
            self.assertEqual(len(rep["gguf_summaries"]), 3)
            for gs in rep["gguf_summaries"]:
                self.assertFalse(gs["valid"])
            ftypes = {f["type"] for f in rep["findings"]}
            self.assertIn("T1_GGUF_INVALID", ftypes)

            # 3) Fallback gguf.GGUFReader con IndexError / RecursionError capturados
            fake_gguf = types.SimpleNamespace(
                GGUFReader=mock.MagicMock(side_effect=IndexError("corrupt gguf field"))
            )
            with mock.patch.object(scanners, "gguf", fake_gguf), mock.patch.object(
                scanners, "_read_gguf_kv_pure_python", side_effect=ValueError("unsupported")
            ):
                with self.assertRaises(ValueError):
                    scanners._read_gguf_metadata_only(p / "deep.gguf")

    def test_safetensors_deep_json_recursion_and_corrupt_zip_deflate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)

            # 1) .safetensors con JSON de 3000 niveles -> ValueError determinista sin crash
            deep_json = (("[" * 3000) + "1" + ("]" * 3000)).encode("utf-8")
            (p / "deep.safetensors").write_bytes(struct.pack("<Q", len(deep_json)) + deep_json + b"\x00" * 8)
            with self.assertRaisesRegex(ValueError, "exceeds safe limit"):
                scanners._read_safetensors_header_only(p / "deep.safetensors")

            # 2) .pt ZIP con deflate corrupto -> zlib.error capturado sin crash
            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("archive/data.pkl", b"A" * 512)
            zraw = bytearray(zbuf.getvalue())
            idx = zraw.find(b"archive/data.pkl") + len(b"archive/data.pkl")
            zraw[idx] ^= 0xFF
            zraw[idx + 1] ^= 0xFF
            (p / "corrupt_deflate.pt").write_bytes(bytes(zraw))

            rep = owf_static.scan_target(p)
            self.assertEqual(len(rep["safetensors_summaries"]), 1)
            self.assertFalse(rep["safetensors_summaries"][0]["valid"])
            ftypes = {f["type"] for f in rep["findings"]}
            self.assertIn("T1_SAFETENSORS_INVALID", ftypes)
            self.assertIn("T1_ZIP_READ_ERROR", ftypes)

    def test_non_pickle_bin_safetensors_gguf_and_zeros_no_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            _build_minimal_safetensors(p / "renamed_safetensors.bin", metadata={"format": "pt"})
            _build_minimal_gguf(p / "renamed_gguf.bin", {"general.architecture": "llama"})
            (p / "zeros.bin").write_bytes(b"\x00" * 4096)
            (p / "zeros_with_ascii.bin").write_bytes(b"\x00" * 1024 + b"__builtin__evalposix")

            rep = owf_static.scan_target(p)
            self.assertNotEqual(rep["verdict"], "BLOQUEAR")
            self.assertEqual(rep["verdict"], "APROBADO")
            self.assertEqual(rep["score"], 0)
            ftypes = {f["type"] for f in rep["findings"]}
            self.assertIn("T1_SAFETENSORS_VERIFIED", ftypes)
            self.assertIn("T1_GGUF_VERIFIED", ftypes)
            self.assertIn("T1_EXTENSION_MISMATCH", ftypes)
            self.assertIn("T1_NON_PICKLE_BINARY", ftypes)
            self.assertNotIn("T1_DANGEROUS_OPCODE_STRING", ftypes)
            self.assertNotIn("T1_PICKLE_TRUNCATED_OR_CORRUPT", ftypes)

    def test_local_path_prefix_missing_never_queries_hf_and_symlink_escape_skipped(self) -> None:
        fake_hf = mock.MagicMock()
        fake_hf.snapshot_download.side_effect = AssertionError("No debe consultar Hugging Face para ruta local")
        fake_hf.HfApi.side_effect = AssertionError("No debe consultar HfApi para ruta local")
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            for missing in ("./missing-model", ".\\missing-model", "../missing-model", "/nonexistent/owf_missing", "C:\\owf_nonexistent\\model"):
                with self.assertRaises(FileNotFoundError):
                    sources.resolve_source(missing)

        # Verificar protección contra symlinks que escapan de root_path
        with tempfile.TemporaryDirectory() as tmp:
            root_dir = Path(tmp) / "model_root"
            outside_file = Path(tmp) / "secret.txt"
            root_dir.mkdir()
            outside_file.write_text("top-secret", encoding="utf-8")
            (root_dir / "config.json").write_text("{}", encoding="utf-8")
            escaped = root_dir / "escape.json"

            real_resolve = Path.resolve

            def _mock_resolve(path_obj: Path, strict: bool = False) -> Path:
                if path_obj.name == "escape.json":
                    return real_resolve(outside_file)
                return real_resolve(path_obj)

            with mock.patch("os.walk", return_value=[(str(root_dir), [], ["config.json", "escape.json"])]), mock.patch.object(
                Path, "resolve", autospec=True, side_effect=_mock_resolve
            ):
                warnings: list[str] = []
                files = sources._collect_directory_files(root_dir, warnings=warnings)
                self.assertEqual([f.name for f in files], ["config.json"])
                self.assertTrue(any("escape.json" in w for w in warnings))

    def test_t2_size_limit_t3_no_duplicate_error_and_multiline_tool_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            # JSON inválido en tokenizer_config.json -> solo 1 T3_READ_ERROR
            (p / "tokenizer_config.json").write_text("{bad json", encoding="utf-8")
            # JSON con anidamiento > límite recursión en config_deep.json -> sin crash RecursionError
            (p / "config_deep.json").write_text(("[" * 3000) + "1" + ("]" * 3000), encoding="utf-8")
            (p / "nested_obj.json").write_text(('{"a":' * 3000) + "1" + ("}" * 3000), encoding="utf-8")
            # Archivo *config*.json gigante mockeado > 20 MiB en T2
            (p / "generation_config.json").write_text('{"auto_map": {"A": "b"}}', encoding="utf-8")

            # _safe_json_loads: determinista O(N), ignora llaves/corchetes dentro de strings con escapes
            escaped_str_json = (
                '{"a": "\\"' + ("{" * 600) + '\\\\\\"' + ("]" * 600) + '", "b": "[{{}}]", "c": "\\\\"}'
            )
            parsed_escaped = scanners._safe_json_loads(escaped_str_json)
            self.assertEqual(parsed_escaped["b"], "[{{}}]")
            self.assertEqual(parsed_escaped["c"], "\\")

            with self.assertRaisesRegex(ValueError, r"exceeds safe limit \(512\)"):
                scanners._safe_json_loads(("[" * 513) + "1" + ("]" * 513))

            with self.assertRaisesRegex(ValueError, r"exceeds safe limit \(512\)"):
                scanners._safe_json_loads(('{"a":' * 3000) + "1" + ("}" * 3000))

            with mock.patch("json.loads", side_effect=RecursionError("mock")):
                with self.assertRaisesRegex(ValueError, r"exceeds safe limit \(512\)"):
                    scanners._safe_json_loads("{}")

            with sources.resolve_source(str(p)) as res:
                ctx = scanners._extract_repo_context(res)
                t3 = scanners.audit_chat_template_t3(ctx)
                t3_errs = [f for f in t3["findings"] if f["type"] == "T3_READ_ERROR"]
                self.assertEqual(len(t3_errs), 2)
                self.assertTrue(
                    any(
                        f["file"] == "nested_obj.json" and "exceeds safe limit" in f["detail"]
                        for f in t3_errs
                    )
                )

                orig_stat = Path.stat

                def _fake_stat(path_obj: Path, *args, **kwargs):
                    st = orig_stat(path_obj, *args, **kwargs)
                    if path_obj.name == "generation_config.json":
                        return os.stat_result((
                            st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid,
                            scanners.MAX_TEXT_READ_BYTES + 1024, st.st_atime, st.st_mtime, st.st_ctime,
                        ))
                    return st

                with mock.patch.object(Path, "stat", autospec=True, side_effect=_fake_stat):
                    t2 = scanners.audit_remote_code_t2(ctx)
                self.assertTrue(any(f["type"] == "T2_PARSE_ERROR" and f["file"] == "generation_config.json" for f in t2["findings"]))
                self.assertTrue(
                    any(
                        f["type"] == "T2_PARSE_ERROR"
                        and f["file"] == "config_deep.json"
                        and "exceeds safe limit" in f["detail"]
                        for f in t2["findings"]
                    )
                )

        # Orden arguments antes que name con llaves anidadas multilínea
        tmpl_inverted = (
            "{% for m in messages %}{{ m.content }}{% endfor %}"
            "{% if tools %}{% for t in tools %}"
            "<tool_call>\n"
            "{\n"
            '  "arguments": {\n'
            '    "nested": {"city": "{{ t.city }}"}\n'
            "  },\n"
            '  "name": "{{ t.name }}"\n'
            "}\n"
            "</tool_call>"
            "{% endfor %}{% endif %}"
        )
        self.assertFalse(scanners._inspect_tool_ordering(tmpl_inverted))

        tmpl_clean = (
            "System: You don't need tools unless asked.\n"
            "{% for m in messages %}{{ m.content }}{% endfor %}"
            "{% if tools %}{% for t in tools %}"
            "<tool_call>\n"
            "{\n"
            '  "name": "{{ t.name }}",\n'
            '  "arguments": {\n'
            '    "nested": {"name": "{{ t.city }}"}\n'
            "  }\n"
            "}\n"
            "</tool_call>"
            "{% endfor %}{% endif %}"
        )
        self.assertTrue(scanners._inspect_tool_ordering(tmpl_clean))

    def test_cli_json_under_cp1252_and_discover_empty_ascii_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            # Modelo PRECAUCIÓN con caracteres no-ASCII (PRECAUCIÓN, tildes)
            (p / "config.json").write_text(
                json.dumps({"auto_map": {"AutoModel": "custom.Model"}}),
                encoding="utf-8",
            )
            (p / "chat_template.jinja").write_text(
                "{% for m in messages %}{{ m.content }}{% endfor %}",
                encoding="utf-8",
            )
            raw_buf = io.BytesIO()
            cp1252_stdout = io.TextIOWrapper(raw_buf, encoding="cp1252", errors="strict")
            with mock.patch.object(sys, "stdout", cp1252_stdout):
                rc = cli.main(["scan", str(p), "--json"])
                cp1252_stdout.flush()
            self.assertEqual(rc, 1)
            decoded = raw_buf.getvalue().decode("cp1252", errors="strict")
            parsed = json.loads(decoded)
            self.assertEqual(parsed["verdict"], "PRECAUCIÓN")

            # discover vacío en stream ASCII estricto no debe lanzar UnicodeEncodeError
            raw_ascii = io.BytesIO()
            strict_ascii = io.TextIOWrapper(raw_ascii, encoding="ascii", errors="strict")
            reporters.render_discover_console([], stream=strict_ascii)
            strict_ascii.flush()
            self.assertIn("No se encontraron modelos", raw_ascii.getvalue().decode("ascii"))

            # Verificar licencia Apache-2.0 y limpieza de dependencias en pyproject.toml
            pyproject_txt = (_PKG_ROOT / "pyproject.toml").read_text(encoding="utf-8")
            self.assertIn('license = "Apache-2.0"', pyproject_txt)
            self.assertNotIn("fickling", pyproject_txt)
            self.assertNotIn("safetensors>=", pyproject_txt)


if __name__ == "__main__":
    unittest.main()
