#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Creado por Francisco Grandón Vergara
"""
Suite de pruebas End-to-End (E2E) para los ejecutables CLI instalados:
- owf-static (version, scan limpio con exportación json/md/html, scan Pickle malicioso, scan SSTI)
- owf-dynamic (version, doctor --json, scan --dry-run con comando Docker endurecido y exportación json/md/html)
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def _resolve_cli_cmd(cli_name: str, module_name: str) -> list[str]:
    """Resuelve el binario CLI instalado junto al intérprete activo, con fallback a -m."""
    scripts_dir = Path(sys.executable).resolve().parent
    for candidate_name in (f"{cli_name}.exe", f"{cli_name}.cmd", cli_name):
        candidate = scripts_dir / candidate_name
        if candidate.is_file():
            return [str(candidate)]
    found_on_path = shutil.which(cli_name)
    if found_on_path:
        return [found_on_path]
    return [sys.executable, "-m", module_name]


def _run_cli(
    cli_name: str,
    module_name: str,
    args: list[str],
    *,
    cwd: Path | None = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess[str]:
    """Ejecuta un CLI en subproceso con codificación UTF-8 determinista."""
    cmd = _resolve_cli_cmd(cli_name, module_name) + args
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _write_clean_safetensors(path: Path) -> None:
    """Genera un archivo .safetensors mínimo y válido para pruebas E2E."""
    payload = b"\x00" * 8
    header = {
        "__metadata__": {"format": "pt"},
        "weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
    }
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)


def _write_clean_gguf(path: Path, chat_template: str) -> None:
    """Genera un archivo GGUF v3 mínimo válido (0 tensores) para pruebas E2E."""
    kv_pairs = {
        "general.architecture": "llama",
        "tokenizer.chat_template": chat_template,
    }
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", len(kv_pairs))
    for key, val in kv_pairs.items():
        kb = key.encode("utf-8")
        vb = val.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)) + kb)
        buf.extend(struct.pack("<I", 8))
        buf.extend(struct.pack("<Q", len(vb)) + vb)
    path.write_bytes(bytes(buf))


class TestCLIEndToEnd(unittest.TestCase):
    """Pruebas E2E reales por subproceso sobre owf-static y owf-dynamic."""

    def test_cli_entrypoints_are_installed(self) -> None:
        static_cmd = _resolve_cli_cmd("owf-static", "owf_static.cli")
        dynamic_cmd = _resolve_cli_cmd("owf-dynamic", "owf_dynamic.cli")
        self.assertEqual(len(static_cmd), 1, f"Se esperaba binario instalado owf-static: {static_cmd}")
        self.assertEqual(len(dynamic_cmd), 1, f"Se esperaba binario instalado owf-dynamic: {dynamic_cmd}")

        res_static = _run_cli("owf-static", "owf_static.cli", ["version", "--json"])
        self.assertEqual(res_static.returncode, 0, res_static.stderr)
        self.assertEqual(json.loads(res_static.stdout)["name"], "owf-static")

        res_dynamic = _run_cli("owf-dynamic", "owf_dynamic.cli", ["version", "--json"])
        self.assertEqual(res_dynamic.returncode, 0, res_dynamic.stderr)
        self.assertEqual(json.loads(res_dynamic.stdout)["name"], "owf-dynamic")

    def test_owf_static_scan_clean_fixture_and_all_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "clean_model"
            out_dir = root / "reports_static"
            model_dir.mkdir()

            _write_clean_safetensors(model_dir / "model.safetensors")
            (model_dir / "tokenizer_config.json").write_text(
                json.dumps({
                    "chat_template": "{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}"
                }),
                encoding="utf-8",
            )

            proc = _run_cli(
                "owf-static",
                "owf_static.cli",
                ["scan", str(model_dir), "--format", "all", "--out-dir", str(out_dir), "--json"],
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")

            payload = json.loads(proc.stdout)
            self.assertEqual(payload["verdict"], "APROBADO")
            self.assertEqual(payload["exit_code"], 0)
            self.assertLess(payload["score"], 20)

            json_files = list(out_dir.glob("*_owf_report.json"))
            md_files = list(out_dir.glob("*_owf_report.md"))
            html_files = list(out_dir.glob("*_owf_report.html"))
            self.assertEqual(len(json_files), 1)
            self.assertEqual(len(md_files), 1)
            self.assertEqual(len(html_files), 1)

            exported_json = json.loads(json_files[0].read_text(encoding="utf-8"))
            self.assertEqual(exported_json["verdict"], "APROBADO")
            md_text = md_files[0].read_text(encoding="utf-8")
            self.assertIn("APROBADO", md_text)
            html_text = html_files[0].read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", html_text)
            self.assertIn("APROBADO", html_text)

    def test_owf_static_scan_blocks_malicious_pickle_and_ssti(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Caso 1: Pickle con opcode peligroso posix.system
            pickle_dir = root / "evil_pickle"
            pickle_dir.mkdir()
            (pickle_dir / "weights.pkl").write_bytes(
                b"\x80\x02cposix\nsystem\nX\x02\x00\x00\x00id\x85R."
            )

            proc_pkl = _run_cli(
                "owf-static",
                "owf_static.cli",
                ["scan", str(pickle_dir), "--json"],
            )
            self.assertEqual(proc_pkl.returncode, 2, f"stderr={proc_pkl.stderr}\nstdout={proc_pkl.stdout}")
            rep_pkl = json.loads(proc_pkl.stdout)
            self.assertEqual(rep_pkl["verdict"], "BLOQUEAR")
            self.assertEqual(rep_pkl["exit_code"], 2)
            self.assertGreaterEqual(rep_pkl["score"], 80)

            # Caso 2: Plantilla Jinja2 con SSTI
            ssti_dir = root / "evil_ssti"
            ssti_dir.mkdir()
            (ssti_dir / "tokenizer_config.json").write_text(
                json.dumps({
                    "chat_template": "{{ lipsum.__globals__.__builtins__.eval('id') }}"
                }),
                encoding="utf-8",
            )

            proc_ssti = _run_cli(
                "owf-static",
                "owf_static.cli",
                ["scan", str(ssti_dir), "--json"],
            )
            self.assertEqual(proc_ssti.returncode, 2, f"stderr={proc_ssti.stderr}\nstdout={proc_ssti.stdout}")
            rep_ssti = json.loads(proc_ssti.stdout)
            self.assertEqual(rep_ssti["verdict"], "BLOQUEAR")
            self.assertEqual(rep_ssti["exit_code"], 2)
            self.assertGreaterEqual(rep_ssti["score"], 80)
            self.assertTrue(rep_ssti["sandbox_blocked_execution"] or bool(rep_ssti["ssti_indicators"]))

    def test_owf_dynamic_doctor_and_dry_run_hardened_docker_with_exports(self) -> None:
        proc_doc = _run_cli("owf-dynamic", "owf_dynamic.cli", ["doctor", "--json"])
        self.assertEqual(proc_doc.returncode, 0, f"stderr={proc_doc.stderr}\nstdout={proc_doc.stdout}")
        doc_payload = json.loads(proc_doc.stdout)
        self.assertEqual(doc_payload["name"], "owf-dynamic")
        self.assertTrue(doc_payload["dependencies"]["owf-static"]["installed"])
        self.assertIn("docker", doc_payload)
        self.assertIn("available", doc_payload["docker"])

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "clean_gguf"
            out_dir = root / "reports_dynamic"
            model_dir.mkdir()
            _write_clean_gguf(
                model_dir / "model.gguf",
                "{% for m in messages %}{{ m.content }}{% endfor %}",
            )

            proc_scan = _run_cli(
                "owf-dynamic",
                "owf_dynamic.cli",
                [
                    "scan",
                    str(model_dir),
                    "--dry-run",
                    "--format",
                    "all",
                    "--out-dir",
                    str(out_dir),
                    "--json",
                ],
            )
            self.assertEqual(proc_scan.returncode, 0, f"stderr={proc_scan.stderr}\nstdout={proc_scan.stdout}")

            dyn_payload = json.loads(proc_scan.stdout)
            self.assertTrue(dyn_payload["ok"])
            self.assertTrue(dyn_payload["dry_run"])
            self.assertEqual(dyn_payload["status"], "DRY_RUN")
            self.assertEqual(dyn_payload["verdict"], "APROBADO")
            self.assertEqual(dyn_payload["exit_code"], 0)

            docker_cmd = dyn_payload["docker_command"]
            docker_cmd_str = dyn_payload["docker_command_str"]
            self.assertIn("--network", docker_cmd)
            net_idx = docker_cmd.index("--network")
            self.assertEqual(docker_cmd[net_idx + 1], "none")
            self.assertIn("--network none", docker_cmd_str)
            self.assertIn("--read-only", docker_cmd)
            self.assertIn("--cap-drop=ALL", docker_cmd)
            self.assertIn("no-new-privileges", docker_cmd)

            json_files = list(out_dir.glob("*_owf_dynamic_report.json"))
            md_files = list(out_dir.glob("*_owf_dynamic_report.md"))
            html_files = list(out_dir.glob("*_owf_dynamic_report.html"))
            self.assertEqual(len(json_files), 1)
            self.assertEqual(len(md_files), 1)
            self.assertEqual(len(html_files), 1)

            self.assertGreater(json_files[0].stat().st_size, 0)
            self.assertGreater(md_files[0].stat().st_size, 0)
            self.assertGreater(html_files[0].stat().st_size, 0)

    def test_cli_json_stdout_under_cp1252_encoding(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "modelo_español"
            model_dir.mkdir()
            _write_clean_safetensors(model_dir / "model.safetensors")
            (model_dir / "config.json").write_text(
                json.dumps({"auto_map": {"AutoModel": "custom.Model"}, "note": "Auditoría 🚀 你好"}),
                encoding="utf-8",
            )
            (model_dir / "chat_template.jinja").write_text(
                "{% for m in messages %}{{ m.content }}{% endfor %}",
                encoding="utf-8",
            )

            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "cp1252"

            static_cmd = _resolve_cli_cmd("owf-static", "owf_static.cli") + [
                "scan",
                str(model_dir),
                "--json",
            ]
            proc_static = subprocess.run(
                static_cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                proc_static.returncode,
                1,
                f"stderr={proc_static.stderr.decode('cp1252', errors='replace')}",
            )
            static_text = proc_static.stdout.decode("cp1252", errors="strict")
            static_payload = json.loads(static_text)
            self.assertEqual(static_payload["verdict"], "PRECAUCIÓN")
            self.assertEqual(static_payload["exit_code"], 1)

            dynamic_cmd = _resolve_cli_cmd("owf-dynamic", "owf_dynamic.cli") + [
                "scan",
                str(model_dir),
                "--dry-run",
                "--json",
            ]
            proc_dynamic = subprocess.run(
                dynamic_cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                proc_dynamic.returncode,
                1,
                f"stderr={proc_dynamic.stderr.decode('cp1252', errors='replace')}",
            )
            dynamic_text = proc_dynamic.stdout.decode("cp1252", errors="strict")
            dynamic_payload = json.loads(dynamic_text)
            self.assertEqual(dynamic_payload["verdict"], "PRECAUCIÓN")
            self.assertEqual(dynamic_payload["exit_code"], 1)


if __name__ == "__main__":
    unittest.main()
