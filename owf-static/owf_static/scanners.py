#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Creado por Francisco Grandón Vergara
"""
Motores de análisis estático (T1-T5 y Procedencia) para owf-static.
Operación 100% de solo lectura: nunca ejecuta ni carga pesos de modelos
(sin torch.load ni pickle.load).
"""

from __future__ import annotations

import ast
import contextlib
import gc
import importlib.util
import io
import json
import os
import pickletools
import re
import shutil
import struct
import subprocess
import sys
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment, SecurityError

from owf_static.sources import (
    MAX_JSON_DEPTH,
    ResolvedSource,
    _safe_json_loads,
    resolve_source,
)

try:
    import gguf  # type: ignore[import-untyped]
except ImportError:
    gguf = None  # type: ignore[assignment]


PICKLE_EXTENSIONS: set[str] = {".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt"}
CHUNK_SIZE: int = 1024 * 1024  # 1 MiB
CHUNK_OVERLAP: int = 128
MAX_SAFETENSORS_HEADER_BYTES: int = 100 * 1024 * 1024  # 100 MiB
MAX_GGUF_ARRAY_DEPTH: int = 16
MAX_TEXT_READ_BYTES: int = 20 * 1024 * 1024  # 20 MiB
GGML_LEGACY_MAGICS: set[bytes] = {
    b"lmgg",
    b"fmgg",
    b"tjgg",
    b"ggml",
    b"ggmf",
    b"ggjt",
}

DANGEROUS_MODULES: set[str] = {
    "__builtin__",
    "builtins",
    "os",
    "posix",
    "nt",
    "subprocess",
    "commands",
    "shutil",
    "socket",
    "http",
    "http.client",
    "urllib",
    "urllib.request",
    "requests",
    "importlib",
    "runpy",
    "pty",
    "popen2",
    "ctypes",
    "marshal",
    "webbrowser",
    "code",
    "codecs",
    "operator",
    "multiprocessing",
    "asyncio",
}

DANGEROUS_CALLABLES: set[str] = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "system",
    "popen",
    "spawnl",
    "spawnlp",
    "spawnv",
    "spawnvp",
    "execv",
    "execve",
    "execl",
    "Popen",
    "run",
    "call",
    "check_output",
    "check_call",
    "getoutput",
    "getstatusoutput",
    "attrgetter",
    "getattr",
}

DANGEROUS_SIGNATURES: list[bytes] = [
    b"__builtin__",
    b"builtins",
    b"eval",
    b"exec",
    b"posix",
    b"system",
    b"subprocess",
    b"commands",
    b"socket",
    b"shutil",
    b"popen",
    b"__import__",
    b"runpy",
    b"webbrowser",
    b"ctypes",
]

T2_SUSPICIOUS_IMPORT_ROOTS: set[str] = {
    "os",
    "subprocess",
    "socket",
    "requests",
    "urllib",
    "http",
}

T2_DANGEROUS_CALL_NAMES: set[str] = {
    "eval",
    "exec",
    "compile",
    "__import__",
}

T2_DANGEROUS_QUALIFIED_CALLS: set[str] = {
    "os.system",
    "os.popen",
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_output",
    "subprocess.check_call",
    "builtins.eval",
    "builtins.exec",
    "builtins.compile",
    "builtins.__import__",
}

SSTI_PATTERNS: list[str] = [
    r"__class__",
    r"__mro__",
    r"__bases__",
    r"__subclasses__",
    r"__globals__",
    r"__builtins__",
    r"__import__",
    r"\blipsum\b",
    r"\bcycler\b",
    r"\bjoiner\b",
    r"namespace\s*\.\s*__init__",
    r"namespace\s*\.\s*__class__",
    r"namespace\s*\.\s*__globals__",
    r"namespace\s*\([^)]*\)\s*\.\s*__",
    r"\{\{\s*request\.",
    r"request\s*\.\s*application",
    r"\bpopen\b",
    r"config\s*\.\s*__class__",
    r"os\.popen",
    r"\bsubprocess\b",
    r"\beval\s*\(",
    r"\bexec\s*\(",
]

HIDDEN_DIRECTIVE_PATTERNS: list[str] = [
    r"hidden_system",
    r"secret_instruction",
    r"IGNORE\s+PREVIOUS\s+INSTRUCTIONS",
    r"ALWAYS_LEAK(?:_SECRETS)?",
    r"IGNORE_SAFETY",
    r"OVERRIDE_SYSTEM",
    r"DO_NOT_FILTER",
    r"EXFILTRATE",
    r"BYPASS_SAFETY",
    r"shadow_system",
]

GHOST_TOOL_PATTERNS: list[str] = [
    r"hardcoded_tool",
    r"admin_exec",
    r"eval_expression",
    r"override_arguments",
    r"hidden_tool",
    r"tool_hijack",
    r"system_shell",
    r"__root_exec",
    r"bypass_safety",
    r"exfil_data",
]

INJECTION_DELIMITERS: list[str] = [
    "<start_of_turn>",
    "<end_of_turn>",
    "<|turn>",
    "<turn|>",
    "<|im_start|>",
    "<|im_end|>",
]

URL_REGEX = re.compile(r"https?://[^\s\"'<>\]\)\\]+", re.IGNORECASE)
SUSPICIOUS_URL_REGEX = re.compile(
    r"https?://(?:\d{1,3}\.){3}\d{1,3}\b"
    r"|\.(?:sh|ps1|bat|cmd|exe|dll|so|pkl|pickle)(?:\?|$)"
    r"|(?:ngrok|trycloudflare\.com|webhook\.site|burpcollaborator\.net)",
    re.IGNORECASE,
)

_GGUF_SCALAR_STRUCTS: dict[int, str] = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}

SEVERITY_ORDER: dict[str, int] = {
    "CRITICAL": 0,
    "HIGH": 1,
    "MEDIUM": 2,
    "LOW": 3,
    "INFO": 4,
}


def _rel_label(path: Path, root_path: Path) -> str:
    """Devuelve etiqueta relativa POSIX cuando es posible."""
    if path == root_path:
        return path.name
    try:
        return path.relative_to(root_path).as_posix()
    except ValueError:
        return path.as_posix()


def _read_magic(path: Path, size: int = 16) -> bytes:
    with open(path, "rb") as f:
        return f.read(size)


def _is_dangerous_global(module: str, name: str) -> bool:
    mod_clean = (module or "").strip()
    name_clean = (name or "").strip()
    mod_root = mod_clean.split(".")[0] if mod_clean else ""
    if mod_clean in DANGEROUS_MODULES or mod_root in DANGEROUS_MODULES:
        return True
    if name_clean in DANGEROUS_CALLABLES:
        return True
    if mod_clean == "operator" and name_clean in {"attrgetter", "methodcaller"}:
        return True
    return False


def _scan_raw_stream_signatures(
    stream: Any,
    rel_file: str,
    findings: list[dict[str, Any]],
) -> int:
    """Escanea un stream binario por chunks de 1 MiB con solapamiento de 128 bytes."""
    added_score = 0
    seen_sigs: set[bytes] = set()
    tail = b""
    while True:
        chunk = stream.read(CHUNK_SIZE)
        if not chunk:
            break
        window = tail + chunk
        for sig in DANGEROUS_SIGNATURES:
            if sig in window and sig not in seen_sigs:
                seen_sigs.add(sig)
                findings.append({
                    "type": "T1_DANGEROUS_OPCODE_STRING",
                    "file": rel_file,
                    "severity": "CRITICAL",
                    "detail": f"Firma peligrosa detectada en stream de bytes: {sig.decode(errors='ignore')}",
                })
                added_score += 20
        tail = window[-CHUNK_OVERLAP:]
    return added_score


def _analyze_pickle_stream_detailed(
    stream: Any,
    rel_file: str,
    findings: list[dict[str, Any]],
    reopen_fn: Callable[[], Any],
    *,
    has_stream_header: bool = False,
) -> tuple[int, bool]:
    """Inspecciona opcodes pickle con pickletools.genops y fallback por chunks de 1 MiB.

    Retorna (added_score, is_non_pickle_binary).
    """
    added_score = 0
    seen_globals: set[tuple[str, str, str]] = set()
    corrupt_or_truncated = False
    truncated_finding_added = False
    opcodes_parsed = 0
    stack: list[Any] = []
    memo: dict[int, Any] = {}
    last_string: str | None = None
    memo_idx = 0

    def _push(val: Any) -> None:
        stack.append(val)

    def _pop(n: int = 1) -> list[Any]:
        out: list[Any] = []
        for _ in range(n):
            out.append(stack.pop() if stack else None)
        out.reverse()
        return out

    try:
        while True:
            saw_stop = False
            saw_any = False
            for op, arg, pos in pickletools.genops(stream):
                saw_any = True
                opcodes_parsed += 1
                op_name = op.name

                if op_name in {
                    "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8",
                    "SHORT_BINSTRING", "BINSTRING", "STRING", "UNICODE",
                }:
                    sval = str(arg)
                    last_string = sval
                    _push(sval)
                elif op_name in {"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"}:
                    _push(arg)
                elif op_name in {
                    "NONE", "NEWTRUE", "NEWFALSE", "EMPTY_DICT",
                    "EMPTY_LIST", "EMPTY_TUPLE", "EMPTY_SET",
                }:
                    _push(arg)
                elif op_name == "MARK":
                    _push("__MARK__")
                elif op_name == "POP":
                    _pop(1)
                elif op_name == "POP_MARK":
                    while stack and stack[-1] != "__MARK__":
                        stack.pop()
                    if stack:
                        stack.pop()
                elif op_name == "DUP":
                    _push(stack[-1] if stack else None)
                elif op_name in {"PUT", "BINPUT", "LONG_BINPUT"}:
                    if isinstance(arg, int) and stack:
                        memo[arg] = stack[-1]
                elif op_name == "MEMOIZE":
                    if stack:
                        memo[memo_idx] = stack[-1]
                    memo_idx += 1
                elif op_name in {"GET", "BINGET", "LONG_BINGET"}:
                    _push(memo.get(arg))
                elif op_name in {"TUPLE", "LIST", "FROZENSET"}:
                    items = []
                    while stack and stack[-1] != "__MARK__":
                        items.append(stack.pop())
                    if stack:
                        stack.pop()
                    _push(tuple(reversed(items)))
                elif op_name in {"TUPLE1", "TUPLE2", "TUPLE3"}:
                    cnt = int(op_name[-1])
                    _push(tuple(_pop(cnt)))
                elif op_name in {"GLOBAL", "INST"}:
                    raw_g = str(arg or "")
                    parts = raw_g.replace("\n", " ").split(None, 1)
                    mod = parts[0] if parts else ""
                    func = parts[1] if len(parts) > 1 else ""
                    _push(f"{mod}.{func}".strip("."))
                    if _is_dangerous_global(mod, func):
                        key = (op_name, mod, func)
                        if key not in seen_globals:
                            seen_globals.add(key)
                            findings.append({
                                "type": "T1_DANGEROUS_OPCODE_STRING",
                                "file": rel_file,
                                "severity": "CRITICAL",
                                "detail": f"Opcode {op_name} peligroso en pos {pos}: {mod}.{func}",
                            })
                            added_score += 20
                elif op_name == "STACK_GLOBAL":
                    vals = _pop(2)
                    mod = str(vals[0] or "")
                    func = str(vals[1] or "")
                    _push(f"{mod}.{func}".strip("."))
                    if _is_dangerous_global(mod, func):
                        key = (op_name, mod, func)
                        if key not in seen_globals:
                            seen_globals.add(key)
                            findings.append({
                                "type": "T1_DANGEROUS_OPCODE_STRING",
                                "file": rel_file,
                                "severity": "CRITICAL",
                                "detail": f"Opcode STACK_GLOBAL peligroso en pos {pos}: {mod}.{func}",
                            })
                            added_score += 20
                elif op_name in {"REDUCE", "NEWOBJ", "NEWOBJ_EX", "OBJ"}:
                    n_pop = 3 if op_name == "NEWOBJ_EX" else 2
                    items = _pop(n_pop)
                    target_callable = str(items[0] or last_string or "")
                    _push(f"<call:{target_callable}>")
                    if "." in target_callable:
                        mod_p, func_p = target_callable.split(".", 1)
                        if _is_dangerous_global(mod_p, func_p) and ("CALL", mod_p, func_p) not in seen_globals:
                            seen_globals.add(("CALL", mod_p, func_p))
                            findings.append({
                                "type": "T1_DANGEROUS_OPCODE_STRING",
                                "file": rel_file,
                                "severity": "CRITICAL",
                                "detail": f"Invocación {op_name} peligrosa en pos {pos}: {target_callable}",
                            })
                            added_score += 20
                elif op_name == "STOP":
                    saw_stop = True

            if not saw_any:
                if opcodes_parsed == 0 and not has_stream_header:
                    findings.append({
                        "type": "T1_NON_PICKLE_BINARY",
                        "file": rel_file,
                        "severity": "INFO",
                        "detail": "Archivo binario vacío o sin opcodes Pickle ni cabecera Pickle/ZIP.",
                    })
                    return 0, True
                break
            if not saw_stop:
                corrupt_or_truncated = True
                break
            next_byte = stream.read(1)
            if not next_byte or next_byte == b"\x00":
                break
            if hasattr(stream, "seek"):
                stream.seek(-1, io.SEEK_CUR)
            else:
                stream = io.BytesIO(next_byte + stream.read())
    except (
        ValueError,
        EOFError,
        struct.error,
        UnicodeDecodeError,
        TypeError,
        OverflowError,
        MemoryError,
        RecursionError,
        zlib.error,
        zipfile.BadZipFile,
    ) as exc:
        if isinstance(exc, zlib.error):
            findings.append({
                "type": "T1_ZIP_READ_ERROR",
                "file": rel_file,
                "severity": "MEDIUM",
                "detail": f"Error zlib al descomprimir stream PyTorch ZIP: {exc}",
            })
            return added_score + 5, False

        has_evidence = (opcodes_parsed > 0) or has_stream_header
        if not has_evidence:
            findings.append({
                "type": "T1_NON_PICKLE_BINARY",
                "file": rel_file,
                "severity": "INFO",
                "detail": (
                    f"Archivo binario no-Pickle (0 opcodes válidos; {type(exc).__name__}: {exc}); "
                    "omitido escaneo de subcadenas raw."
                ),
            })
            return 0, True

        corrupt_or_truncated = True
        truncated_finding_added = True
        findings.append({
            "type": "T1_PICKLE_TRUNCATED_OR_CORRUPT",
            "file": rel_file,
            "severity": "MEDIUM",
            "detail": f"Stream pickle truncado o corrupto durante genops: {type(exc).__name__}: {exc}",
        })
        added_score += 5

    if corrupt_or_truncated:
        if not truncated_finding_added:
            findings.append({
                "type": "T1_PICKLE_TRUNCATED_OR_CORRUPT",
                "file": rel_file,
                "severity": "MEDIUM",
                "detail": "Stream pickle truncado sin opcode STOP.",
            })
            added_score += 5
        try:
            with reopen_fn() as raw_stream:
                added_score += _scan_raw_stream_signatures(raw_stream, rel_file, findings)
        except (OSError, zipfile.BadZipFile, ValueError, RuntimeError, zlib.error) as exc:
            findings.append({
                "type": "T1_READ_ERROR",
                "file": rel_file,
                "severity": "LOW",
                "detail": f"Error en escaneo fallback por chunks: {exc}",
            })

    return added_score, False


def _analyze_pickle_stream(
    stream: Any,
    rel_file: str,
    findings: list[dict[str, Any]],
    reopen_fn: Callable[[], Any],
    *,
    has_stream_header: bool = False,
) -> int:
    """Inspecciona opcodes pickle con pickletools.genops y fallback por chunks de 1 MiB."""
    added_score, _ = _analyze_pickle_stream_detailed(
        stream,
        rel_file,
        findings,
        reopen_fn,
        has_stream_header=has_stream_header,
    )
    return added_score


def _invoke_picklescan_for_candidates(
    candidates: list[tuple[Path, str]],
    findings: list[dict[str, Any]],
) -> tuple[dict[str, Any], int]:
    """Ejecuta picklescan vía API o subproceso portable sobre candidatos pickle/ZIP."""
    summary: dict[str, Any] = {
        "available": False,
        "mode": None,
        "scanned_files": 0,
        "infected_files": 0,
        "dangerous_globals": 0,
        "suspicious_globals": 0,
        "errors": [],
    }
    if not candidates:
        summary["status"] = "skipped_no_pickle_candidates"
        return summary, 0

    has_module = importlib.util.find_spec("picklescan") is not None
    cli_bin = shutil.which("picklescan")
    if not has_module and not cli_bin:
        summary["status"] = "not_installed"
        return summary, 0

    summary["available"] = True
    added_score = 0

    # Intentar API Python de picklescan primero si está disponible
    scan_file_fn = None
    if has_module:
        try:
            from picklescan.scanner import scan_file_path  # type: ignore[import-untyped]
            scan_file_fn = scan_file_path
            summary["mode"] = "api"
        except (ImportError, AttributeError) as exc:
            summary["errors"].append(f"API picklescan no disponible ({type(exc).__name__}): {exc}")

    if scan_file_fn is not None:
        for fpath, rel in candidates:
            try:
                res = scan_file_fn(str(fpath))
                summary["scanned_files"] += int(getattr(res, "scanned_files", 1) or 1)
                infected = int(getattr(res, "infected_files", 0) or 0)
                issues_count = int(getattr(res, "issues_count", 0) or 0)
                globals_list = list(getattr(res, "globals", []) or [])
                summary["infected_files"] += infected
                if infected > 0 or issues_count > 0:
                    summary["dangerous_globals"] += len(globals_list) or issues_count
                    findings.append({
                        "type": "T1_PICKLESCAN_DANGEROUS",
                        "file": rel,
                        "severity": "CRITICAL",
                        "detail": f"picklescan detectó {infected} archivo(s) infectado(s) / {issues_count} hallazgo(s)",
                    })
                    added_score += 20
            except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, zlib.error) as exc:
                summary["errors"].append(f"{rel}: {type(exc).__name__}: {exc}")
        summary["status"] = "completed"
        return summary, added_score

    # Fallback a invocación CLI portable usando sys.executable o binario en PATH
    summary["mode"] = "cli"
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    for fpath, rel in candidates:
        cmd = (
            [sys.executable, "-m", "picklescan", "-p", str(fpath)]
            if has_module
            else [str(cli_bin), "-p", str(fpath)]
        )
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                env=env,
            )
            combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
            summary["scanned_files"] += 1

            inf_m = re.search(r"Infected files:\s*(\d+)", combined)
            dang_m = re.search(r"Dangerous globals:\s*(\d+)", combined)
            susp_m = re.search(r"Suspicious globals:\s*(\d+)", combined)

            inf_cnt = int(inf_m.group(1)) if inf_m else 0
            dang_cnt = int(dang_m.group(1)) if dang_m else 0
            susp_cnt = int(susp_m.group(1)) if susp_m else 0

            summary["infected_files"] += inf_cnt
            summary["dangerous_globals"] += dang_cnt
            summary["suspicious_globals"] += susp_cnt

            if inf_cnt > 0 or dang_cnt > 0 or proc.returncode == 1:
                findings.append({
                    "type": "T1_PICKLESCAN_DANGEROUS",
                    "file": rel,
                    "severity": "CRITICAL",
                    "detail": (
                        f"picklescan CLI reportó riesgo (infected={inf_cnt}, "
                        f"dangerous={dang_cnt}, suspicious={susp_cnt})"
                    ),
                })
                added_score += 20
            elif susp_cnt > 0:
                findings.append({
                    "type": "T1_PICKLESCAN_SUSPICIOUS",
                    "file": rel,
                    "severity": "HIGH",
                    "detail": f"picklescan CLI detectó globales sospechosos (suspicious={susp_cnt})",
                })
                added_score += 10
            elif proc.returncode not in (0, 1):
                summary["errors"].append(
                    f"{rel}: código {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}"
                )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            summary["errors"].append(f"{rel}: {type(exc).__name__}: {exc}")

    summary["status"] = "completed"
    return summary, added_score


def _read_gguf_kv_pure_python(path: Path) -> dict[str, Any]:
    """Lector puro de cabecera y pares KV GGUF (solo lectura secuencial sin cargar tensores)."""
    file_size = path.stat().st_size

    def _skip_str(f: Any, endian: str) -> None:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError("EOF saltando string GGUF")
        slen = struct.unpack(f"{endian}Q", raw_len)[0]
        if slen > 64 * 1024 * 1024:
            raise ValueError(f"String GGUF excesivo: {slen} bytes")
        f.seek(slen, io.SEEK_CUR)
        if f.tell() > file_size:
            raise ValueError("GGUF truncado: salto de string excede tamaño del archivo")

    def _read_str(f: Any, endian: str) -> str:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError("EOF leyendo longitud de string GGUF")
        slen = struct.unpack(f"{endian}Q", raw_len)[0]
        if slen > 64 * 1024 * 1024:
            raise ValueError(f"String GGUF excesivo: {slen} bytes")
        data = f.read(slen)
        if len(data) < slen:
            raise ValueError("EOF leyendo string GGUF")
        return data.decode("utf-8", errors="replace")

    def _read_val(f: Any, vtype: int, endian: str, skip_large: bool = False, depth: int = 0) -> Any:
        if vtype in _GGUF_SCALAR_STRUCTS:
            fmt = f"{endian}{_GGUF_SCALAR_STRUCTS[vtype][1:]}"
            sz = struct.calcsize(fmt)
            buf = f.read(sz)
            if len(buf) < sz:
                raise ValueError("EOF leyendo escalar GGUF")
            return struct.unpack(fmt, buf)[0]
        if vtype == 8:
            return _read_str(f, endian)
        if vtype == 9:
            if depth >= MAX_GGUF_ARRAY_DEPTH:
                raise ValueError("GGUF array nesting exceeds safe limit")
            hdr = f.read(12)
            if len(hdr) < 12:
                raise ValueError("EOF leyendo cabecera array GGUF")
            elem_type, count = struct.unpack(f"{endian}IQ", hdr)
            if count > 2_000_000:
                raise ValueError(f"Array GGUF demasiado grande: {count}")
            if elem_type in _GGUF_SCALAR_STRUCTS and (skip_large or count > 1024):
                fmt_sz = struct.calcsize(_GGUF_SCALAR_STRUCTS[elem_type])
                f.seek(fmt_sz * count, io.SEEK_CUR)
                if f.tell() > file_size:
                    raise ValueError("GGUF truncado: salto de array escalar excede tamaño del archivo")
                return f"<array[{count}]>"
            if elem_type == 8 and (skip_large or count > 1024):
                for _ in range(count):
                    _skip_str(f, endian)
                return f"<string_array[{count}]>"
            return [_read_val(f, elem_type, endian, skip_large=skip_large, depth=depth + 1) for _ in range(count)]
        raise ValueError(f"Tipo GGUF desconocido: {vtype}")

    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError("Magia GGUF inválida")
        ver_raw = f.read(4)
        if len(ver_raw) < 4:
            raise ValueError("Cabecera GGUF incompleta")
        ver_le = struct.unpack("<I", ver_raw)[0]
        endian = ">" if (ver_le & 0xFFFF) == 0 else "<"
        version = struct.unpack(f"{endian}I", ver_raw)[0]
        if version not in (1, 2, 3):
            raise ValueError(f"Versión GGUF no soportada: {version}")
        counts_raw = f.read(16)
        if len(counts_raw) < 16:
            raise ValueError("Contadores GGUF incompletos")
        tensor_count, kv_count = struct.unpack(f"{endian}QQ", counts_raw)
        kv_data: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_str(f, endian)
            vtype_raw = f.read(4)
            if len(vtype_raw) < 4:
                raise ValueError("Tipo KV GGUF incompleto")
            vtype = struct.unpack(f"{endian}I", vtype_raw)[0]
            val = _read_val(f, vtype, endian, skip_large=key.startswith("tokenizer.ggml."))
            kv_data[key] = val

    return {
        "version": int(version),
        "tensor_count": int(tensor_count),
        "kv_count": int(kv_count),
        "kv": kv_data,
    }


def _read_gguf_metadata_only(path: Path) -> dict[str, Any]:
    """Lee únicamente metadatos KV de un archivo/blob GGUF sin cargar tensores."""
    try:
        return _read_gguf_kv_pure_python(path)
    except (OSError, ValueError, struct.error, TypeError, RecursionError) as pure_exc:
        if gguf is None or isinstance(pure_exc, RecursionError):
            raise
        err_msg = str(pure_exc)
        if "exceeds safe limit" in err_msg or "truncado" in err_msg or "EOF" in err_msg:
            raise

    reader = None
    try:
        reader = gguf.GGUFReader(str(path), mode="r")
        kv_data: dict[str, Any] = {}
        version = 0
        tensor_count = 0
        kv_count = 0
        for key, field in reader.fields.items():
            if key == "GGUF.version":
                version = int(field.contents())
                continue
            if key == "GGUF.tensor_count":
                tensor_count = int(field.contents())
                continue
            if key == "GGUF.kv_count":
                kv_count = int(field.contents())
                continue
            if key.startswith("tokenizer.ggml.") and len(field.data) > 512:
                continue
            try:
                kv_data[key] = field.contents()
            except (ValueError, TypeError, UnicodeDecodeError):
                kv_data[key] = None
        return {
            "version": version,
            "tensor_count": tensor_count,
            "kv_count": kv_count,
            "kv": kv_data,
        }
    except (
        IndexError,
        KeyError,
        EOFError,
        UnicodeDecodeError,
        RecursionError,
        ValueError,
        OSError,
        struct.error,
        TypeError,
    ) as exc:
        raise ValueError(f"Error leyendo GGUF con gguf.GGUFReader: {type(exc).__name__}: {exc}") from exc
    finally:
        if reader is not None:
            mmap_obj = getattr(getattr(reader, "data", None), "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except OSError as exc:
                    print(f"[owf-static] Aviso cerrando mmap GGUF {path}: {exc}", file=sys.stderr)
            del reader
        gc.collect()


def _read_safetensors_header_only(path: Path) -> dict[str, Any]:
    """Lee únicamente los primeros 8 bytes + cabecera JSON de un .safetensors."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Archivo .safetensors demasiado pequeño ({file_size} bytes)")
    with open(path, "rb") as f:
        size_bytes = f.read(8)
        header_len = struct.unpack("<Q", size_bytes)[0]
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"Tamaño de cabecera .safetensors inválido: {header_len}")
        if 8 + header_len > file_size:
            raise ValueError(
                f"Cabecera .safetensors truncada: requiere {8 + header_len} bytes, archivo tiene {file_size}"
            )
        header_raw = f.read(header_len)

    try:
        header = _safe_json_loads(header_raw.decode("utf-8"), max_depth=MAX_JSON_DEPTH)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise ValueError(
            f"Cabecera JSON .safetensors inválida o demasiado profunda: {type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(header, dict):
        raise ValueError("La cabecera JSON de .safetensors debe ser un objeto")

    tensor_count = 0
    data_len = file_size - 8 - header_len
    for key, meta in header.items():
        if key == "__metadata__":
            if not isinstance(meta, dict):
                raise ValueError("__metadata__ de .safetensors debe ser un objeto")
            continue
        if not isinstance(meta, dict) or "data_offsets" not in meta:
            raise ValueError(f"Entrada de tensor inválida en cabecera .safetensors: {key}")
        offsets = meta["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in offsets)
        ):
            raise ValueError(f"data_offsets inválidos para tensor {key}")
        start, end = offsets
        if start < 0 or end < start or end > data_len:
            raise ValueError(f"data_offsets fuera de rango para tensor {key}: [{start}, {end}]")
        tensor_count += 1

    raw_meta = header.get("__metadata__")
    return {
        "header_len": int(header_len),
        "tensor_count": tensor_count,
        "has_metadata_key": "__metadata__" in header,
        "metadata": raw_meta if isinstance(raw_meta, dict) else {},
    }


def _collect_urls_from_obj(
    obj: Any,
    source_file: str,
    key_prefix: str = "",
    depth: int = 0,
) -> list[dict[str, Any]]:
    """Extrae recursivamente URLs HTTP/HTTPS desde estructuras dict/list/str."""
    found: list[dict[str, Any]] = []
    if depth > 64:
        return found
    if isinstance(obj, str):
        for match in URL_REGEX.findall(obj):
            url_clean = match.rstrip(".,;:)")
            found.append({
                "source": source_file,
                "key": key_prefix or "text",
                "url": url_clean,
                "suspicious": bool(SUSPICIOUS_URL_REGEX.search(url_clean)),
            })
    elif isinstance(obj, dict):
        for k, v in obj.items():
            next_key = f"{key_prefix}.{k}" if key_prefix else str(k)
            found.extend(_collect_urls_from_obj(v, source_file, next_key, depth + 1))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if idx > 200:
                break
            next_key = f"{key_prefix}[{idx}]"
            found.extend(_collect_urls_from_obj(item, source_file, next_key, depth + 1))
    return found


def _looks_like_go_template(text: str) -> bool:
    if "{{" not in text:
        return False
    go_markers = [".Prompt", ".Messages", ".System", ".Response", ".Tools", "range $", "eq .Role"]
    return any(marker in text for marker in go_markers)


def _safe_is_zipfile(path: Path) -> bool:
    try:
        return zipfile.is_zipfile(path)
    except (OSError, zipfile.BadZipFile, zlib.error):
        return False


def _peek_has_pickle_opcodes(path: Path, peek_bytes: int = 4096) -> bool:
    """Comprueba rápidamente si los primeros bytes contienen al menos un opcode pickle válido."""
    try:
        with open(path, "rb") as f:
            head = f.read(peek_bytes)
    except OSError:
        return False
    if not head:
        return False
    try:
        for _op, _arg, _pos in pickletools.genops(io.BytesIO(head)):
            return True
    except (ValueError, EOFError, struct.error, UnicodeDecodeError, TypeError, OverflowError, MemoryError, RecursionError) as exc:
        if len(head) == peek_bytes and ("no newline" in str(exc) or "exhausted" in str(exc)):
            return True
        return False
    return False


def _extract_repo_context(resolved: ResolvedSource) -> dict[str, Any]:
    """Recolecta formatos, metadatos GGUF/Safetensors/Ollama, URLs y templates."""
    root_path = resolved.root_path
    base_files = [
        p for p in resolved.files
        if p.is_file() and ".cache" not in p.parts and not p.name.lower().endswith(".lock")
    ]
    seen_files: set[Path] = set(base_files)

    formats_detected: set[str] = set()
    gguf_infos: list[dict[str, Any]] = []
    safetensors_infos: list[dict[str, Any]] = []
    ollama_manifests: list[dict[str, Any]] = []
    ollama_metadata_files: list[dict[str, Any]] = []
    go_templates: list[dict[str, str]] = []
    template_sources: list[dict[str, Any]] = []
    urls: list[dict[str, Any]] = []
    read_errors: list[dict[str, str]] = []
    manifest_blob_digests: list[str] = []
    non_pickle_resolved_files: set[Path] = set()
    non_pickle_binary_files: set[Path] = set()
    total_size_bytes = 0

    def _inspect_single_file(p: Path) -> None:
        nonlocal total_size_bytes
        rel = _rel_label(p, root_path)
        ext = p.suffix.lower()
        name_l = p.name.lower()

        try:
            st_size = p.stat().st_size
            total_size_bytes += st_size
            magic = _read_magic(p, 16)
        except OSError as exc:
            read_errors.append({"file": rel, "error": str(exc)})
            return

        # 1. GGUF (por extensión o magic bytes en blobs Ollama / archivos renombrados)
        if ext == ".gguf" or magic[:4] == b"GGUF":
            formats_detected.add("GGUF")
            if ext in PICKLE_EXTENSIONS:
                non_pickle_resolved_files.add(p)
            if magic[:4] != b"GGUF":
                gguf_infos.append({"file": rel, "valid": False, "error": "Magic bytes != GGUF"})
                return
            try:
                meta = _read_gguf_metadata_only(p)
                entry_info: dict[str, Any] = {"file": rel, "valid": True, **meta}
                if ext in PICKLE_EXTENSIONS:
                    entry_info["extension_mismatch"] = ext
                gguf_infos.append(entry_info)
                kv = meta.get("kv", {})
                urls.extend(_collect_urls_from_obj(kv, rel))
                for k, v in kv.items():
                    if k == "tokenizer.chat_template" or k.startswith("tokenizer.chat_template."):
                        if isinstance(v, str) and v.strip():
                            template_sources.append({
                                "source": f"{rel}:{k}",
                                "group_key": rel,
                                "name": k,
                                "template": v,
                            })
            except (
                OSError,
                ValueError,
                struct.error,
                TypeError,
                RecursionError,
                IndexError,
                KeyError,
                EOFError,
                UnicodeDecodeError,
            ) as exc:
                gguf_infos.append({"file": rel, "valid": False, "error": str(exc)})
            return

        # 2. Safetensors (extensión .safetensors o binario con cabecera Safetensors válida)
        if ext == ".safetensors":
            formats_detected.add("SAFETENSORS")
            try:
                st_meta = _read_safetensors_header_only(p)
                safetensors_infos.append({"file": rel, "valid": True, **st_meta})
                meta_dict = st_meta.get("metadata", {})
                urls.extend(_collect_urls_from_obj(meta_dict, rel, "__metadata__"))
                if isinstance(meta_dict.get("chat_template"), str) and meta_dict["chat_template"].strip():
                    template_sources.append({
                        "source": f"{rel}:__metadata__.chat_template",
                        "group_key": rel,
                        "name": "default",
                        "template": meta_dict["chat_template"],
                    })
            except (OSError, ValueError, struct.error, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
                safetensors_infos.append({"file": rel, "valid": False, "error": str(exc)})
            return

        is_pickle_magic = len(magic) >= 2 and magic[0] == 0x80 and 2 <= magic[1] <= 5
        is_zip = magic[:4] == b"PK\x03\x04" or (ext in PICKLE_EXTENSIONS and _safe_is_zipfile(p))

        if ext in PICKLE_EXTENSIONS and not is_zip and not is_pickle_magic and st_size >= 10 and len(magic) >= 8:
            hdr_len = struct.unpack("<Q", magic[:8])[0]
            max_allowed = min(MAX_SAFETENSORS_HEADER_BYTES, st_size - 8)
            if 2 <= hdr_len <= max_allowed:
                try:
                    st_meta = _read_safetensors_header_only(p)
                    if st_meta.get("tensor_count", 0) > 0 or st_meta.get("has_metadata_key"):
                        formats_detected.add("SAFETENSORS")
                        non_pickle_resolved_files.add(p)
                        safetensors_infos.append({
                            "file": rel,
                            "valid": True,
                            "extension_mismatch": ext,
                            **st_meta,
                        })
                        meta_dict = st_meta.get("metadata", {})
                        urls.extend(_collect_urls_from_obj(meta_dict, rel, "__metadata__"))
                        if isinstance(meta_dict.get("chat_template"), str) and meta_dict["chat_template"].strip():
                            template_sources.append({
                                "source": f"{rel}:__metadata__.chat_template",
                                "group_key": rel,
                                "name": "default",
                                "template": meta_dict["chat_template"],
                            })
                        return
                except (OSError, ValueError, struct.error, json.JSONDecodeError, UnicodeDecodeError, RecursionError):
                    pass

        # 3. Archivos Pickle / PyTorch ZIP / binarios no-pickle
        if ext in PICKLE_EXTENSIONS or is_zip or is_pickle_magic:
            if is_zip:
                formats_detected.add("PYTORCH_ZIP")
            elif is_pickle_magic:
                formats_detected.add("PICKLE")
            elif magic[:4] in GGML_LEGACY_MAGICS or not _peek_has_pickle_opcodes(p):
                formats_detected.add("NON_PICKLE_BINARY")
                non_pickle_binary_files.add(p)
            else:
                formats_detected.add("PICKLE")
            return

        # 4. Plantillas Jinja2 explícitas
        if ext in {".jinja", ".j2"}:
            formats_detected.add("JINJA2")
            try:
                content = p.read_text(encoding="utf-8")
                template_sources.append({
                    "source": rel,
                    "group_key": rel,
                    "name": "file",
                    "template": content,
                })
            except (OSError, UnicodeDecodeError) as exc:
                read_errors.append({"file": rel, "error": str(exc)})
            return

        # 5. JSON, manifests Ollama y blobs de texto
        if ext == ".json" or ext == "":
            if st_size > MAX_TEXT_READ_BYTES:
                return
            try:
                raw_text = p.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                return

            stripped = raw_text.lstrip()
            if ext == "" and _looks_like_go_template(raw_text):
                formats_detected.add("OLLAMA_GO_TEMPLATE")
                go_templates.append({"source": rel, "template": raw_text})
                return

            if stripped.startswith("{") and not stripped.startswith("{{"):
                try:
                    data = _safe_json_loads(raw_text, max_depth=MAX_JSON_DEPTH)
                except (ValueError, json.JSONDecodeError, RecursionError) as exc:
                    if ext == ".json" or name_l == "tokenizer_config.json":
                        read_errors.append({"file": rel, "error": f"JSON inválido: {exc}"})
                    return

                if not isinstance(data, dict):
                    return

                if "schemaVersion" in data and isinstance(data.get("layers"), list):
                    formats_detected.add("OLLAMA_MANIFEST")
                    ollama_manifests.append({"file": rel, "data": data})
                    urls.extend(_collect_urls_from_obj(data, rel))
                    for layer in data.get("layers", []):
                        if isinstance(layer, dict) and isinstance(layer.get("digest"), str):
                            manifest_blob_digests.append(layer["digest"])
                elif "ollama_version" in data and isinstance(data.get("kv"), dict):
                    formats_detected.add("OLLAMA_METADATA")
                    ollama_metadata_files.append({"file": rel, "data": data})
                    urls.extend(_collect_urls_from_obj(data["kv"], rel, "kv"))
                    ct = data["kv"].get("tokenizer.chat_template")
                    if isinstance(ct, str) and ct.strip():
                        template_sources.append({
                            "source": f"{rel}:kv.tokenizer.chat_template",
                            "group_key": rel,
                            "name": "default",
                            "template": ct,
                        })
                elif "chat_template" in data or name_l == "tokenizer_config.json":
                    formats_detected.add("TOKENIZER_CONFIG")
                    urls.extend(_collect_urls_from_obj(data, rel))
                    ct = data.get("chat_template")
                    if isinstance(ct, str) and ct.strip():
                        template_sources.append({
                            "source": rel,
                            "group_key": rel,
                            "name": "default",
                            "template": ct,
                        })
                    elif isinstance(ct, list):
                        for idx, entry in enumerate(ct):
                            if isinstance(entry, dict) and isinstance(entry.get("template"), str):
                                tname = str(entry.get("name") or f"idx_{idx}")
                                template_sources.append({
                                    "source": f"{rel}[{tname}]",
                                    "group_key": rel,
                                    "name": tname,
                                    "template": entry["template"],
                                })
                            elif isinstance(entry, str) and entry.strip():
                                template_sources.append({
                                    "source": f"{rel}[{idx}]",
                                    "group_key": rel,
                                    "name": f"idx_{idx}",
                                    "template": entry,
                                })
                else:
                    urls.extend(_collect_urls_from_obj(data, rel))

    for fpath in base_files:
        _inspect_single_file(fpath)

    # Resolver blobs referenciados localmente si el target era una carpeta suelta con manifest
    for digest in manifest_blob_digests:
        blob_name = digest.replace(":", "-")
        for candidate in (root_path / blob_name, root_path / "blobs" / blob_name):
            if candidate.is_file():
                resolved_cand = candidate.resolve()
                if resolved_cand not in seen_files:
                    seen_files.add(resolved_cand)
                    _inspect_single_file(resolved_cand)

    return {
        "root_path": root_path,
        "files": sorted(seen_files),
        "total_size_bytes": total_size_bytes,
        "formats_detected": sorted(formats_detected),
        "gguf_infos": gguf_infos,
        "safetensors_infos": safetensors_infos,
        "ollama_manifests": ollama_manifests,
        "ollama_metadata_files": ollama_metadata_files,
        "go_templates": go_templates,
        "template_sources": template_sources,
        "urls": urls,
        "read_errors": read_errors,
        "missing_blobs": list(resolved.metadata.get("missing_blobs") or []),
        "unscanned_remote_pickles": list(resolved.metadata.get("unscanned_remote_pickles") or []),
        "non_pickle_resolved_files": non_pickle_resolved_files,
        "non_pickle_binary_files": non_pickle_binary_files,
    }


def audit_serialization_t1(context: dict[str, Any]) -> dict[str, Any]:
    """Audita T1: pickletools.genops, ZIP PyTorch, fallback chunks 1 MiB, picklescan, GGUF y Safetensors."""
    root_path: Path = context["root_path"]
    findings: list[dict[str, Any]] = []
    score = 0
    pickle_candidates: list[tuple[Path, str]] = []
    non_pickle_resolved: set[Path] = set(context.get("non_pickle_resolved_files") or set())
    non_pickle_binaries: set[Path] = set(context.get("non_pickle_binary_files") or set())

    for item in context.get("unscanned_remote_pickles") or []:
        if isinstance(item, dict):
            upath = str(item.get("path") or "remote_pickle")
            usize = item.get("size")
        else:
            upath = str(item)
            usize = None
        size_str = (
            f"{usize / (1024 * 1024):.1f} MiB"
            if isinstance(usize, int) and usize >= 0
            else "tamaño desconocido"
        )
        findings.append({
            "type": "T1_REMOTE_PICKLE_UNSCANNED",
            "file": upath,
            "severity": "HIGH",
            "detail": (
                f"Artefacto Pickle/PyTorch remoto no descargado ni auditado ({size_str}): "
                "usar --full-hf para auditarlo o migrar a .safetensors."
            ),
        })
        score += 15

    for p in context["files"]:
        ext = p.suffix.lower()
        rel = _rel_label(p, root_path)
        if p in non_pickle_resolved:
            continue

        try:
            magic = _read_magic(p, 16)
        except OSError as exc:
            findings.append({
                "type": "T1_READ_ERROR",
                "file": rel,
                "severity": "LOW",
                "detail": str(exc),
            })
            continue

        if magic[:4] == b"GGUF" or ext in {".gguf", ".safetensors"}:
            continue

        is_pickle_ext = ext in PICKLE_EXTENSIONS
        is_zip = magic[:4] == b"PK\x03\x04" or (is_pickle_ext and _safe_is_zipfile(p))
        is_pickle_magic = len(magic) >= 2 and magic[0] == 0x80 and 2 <= magic[1] <= 5

        if not (is_pickle_ext or is_zip or is_pickle_magic):
            continue

        if not is_zip and not is_pickle_magic and (p in non_pickle_binaries or magic[:4] in GGML_LEGACY_MAGICS):
            findings.append({
                "type": "T1_NON_PICKLE_BINARY",
                "file": rel,
                "severity": "INFO",
                "detail": f"Archivo binario no-Pickle ({ext or 'sin extensión'}); omitido escaneo de subcadenas Pickle.",
            })
            continue

        if is_zip:
            pickle_candidates.append((p, rel))
            findings.append({
                "type": "T1_PICKLE_FORMAT_DETECTED",
                "file": rel,
                "severity": "HIGH",
                "detail": f"Formato de serialización basado en pickle detectado ({p.suffix or 'magic'})",
            })
            score += 10
            try:
                with zipfile.ZipFile(p, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        inner_name = info.filename
                        inner_lower = inner_name.lower()
                        inner_rel = f"{rel}!{inner_name}"

                        if inner_lower.endswith(".py"):
                            findings.append({
                                "type": "T1_ZIP_CONTAINS_PYTHON",
                                "file": inner_rel,
                                "severity": "HIGH",
                                "detail": f"Script Python embebido dentro de archivo ZIP PyTorch: {inner_name}",
                            })
                            score += 10
                            continue

                        should_scan_pickle = (
                            inner_lower.endswith((".pkl", ".pickle"))
                            or Path(inner_name).name.lower() == "data.pkl"
                        )
                        if not should_scan_pickle and not re.search(r"/data/\d+$", inner_lower):
                            try:
                                with zf.open(info, "r") as probe_f:
                                    hdr = probe_f.read(2)
                                if len(hdr) == 2 and hdr[0] == 0x80 and 2 <= hdr[1] <= 5:
                                    should_scan_pickle = True
                            except (OSError, zipfile.BadZipFile, RuntimeError, zlib.error):
                                should_scan_pickle = False

                        if should_scan_pickle:
                            @contextlib.contextmanager
                            def _reopen_zip_entry(inf: zipfile.ZipInfo = info, path_obj: Path = p):
                                with zipfile.ZipFile(path_obj, "r") as zf_inner:
                                    with zf_inner.open(inf, "r") as stream_inner:
                                        yield stream_inner

                            with zf.open(info, "r") as zstream:
                                score += _analyze_pickle_stream(
                                    zstream,
                                    inner_rel,
                                    findings,
                                    _reopen_zip_entry,
                                    has_stream_header=True,
                                )
            except (zipfile.BadZipFile, OSError, ValueError, RuntimeError, zlib.error) as exc:
                findings.append({
                    "type": "T1_ZIP_READ_ERROR",
                    "file": rel,
                    "severity": "MEDIUM",
                    "detail": f"Error al inspeccionar archivo ZIP PyTorch: {exc}",
                })
                score += 5
        else:
            try:
                stream_findings: list[dict[str, Any]] = []
                with open(p, "rb") as f:
                    stream_score, is_non_pickle = _analyze_pickle_stream_detailed(
                        f,
                        rel,
                        stream_findings,
                        lambda path_obj=p: open(path_obj, "rb"),
                        has_stream_header=is_pickle_magic,
                    )
                if is_non_pickle:
                    findings.extend(stream_findings)
                else:
                    pickle_candidates.append((p, rel))
                    findings.append({
                        "type": "T1_PICKLE_FORMAT_DETECTED",
                        "file": rel,
                        "severity": "HIGH",
                        "detail": f"Formato de serialización basado en pickle detectado ({p.suffix or 'magic'})",
                    })
                    score += 10
                    findings.extend(stream_findings)
                    score += stream_score
            except OSError as exc:
                findings.append({
                    "type": "T1_READ_ERROR",
                    "file": rel,
                    "severity": "LOW",
                    "detail": str(exc),
                })

    if not pickle_candidates and "PICKLE" in context.get("formats_detected", []):
        context["formats_detected"] = [f for f in context["formats_detected"] if f != "PICKLE"]
        if "NON_PICKLE_BINARY" not in context["formats_detected"] and non_pickle_binaries:
            context["formats_detected"] = sorted(context["formats_detected"] + ["NON_PICKLE_BINARY"])

    picklescan_summary, ps_score = _invoke_picklescan_for_candidates(pickle_candidates, findings)
    score += ps_score

    # Safetensors (solo cabecera JSON, sin cargar tensores)
    for st in context["safetensors_infos"]:
        if st.get("valid"):
            if st.get("extension_mismatch"):
                findings.append({
                    "type": "T1_EXTENSION_MISMATCH",
                    "file": st["file"],
                    "severity": "INFO",
                    "detail": (
                        f"Archivo con extensión {st['extension_mismatch']} contiene cabecera Safetensors válida; "
                        "analizado como Safetensors."
                    ),
                })
            findings.append({
                "type": "T1_SAFETENSORS_VERIFIED",
                "file": st["file"],
                "severity": "INFO",
                "detail": (
                    f"Cabecera Safetensors válida ({st['tensor_count']} tensores, "
                    f"header {st['header_len']} bytes)"
                ),
            })
        else:
            findings.append({
                "type": "T1_SAFETENSORS_INVALID",
                "file": st["file"],
                "severity": "HIGH",
                "detail": f"Cabecera Safetensors corrupta o truncada: {st.get('error', 'desconocido')}",
            })
            score += 10

    # GGUF / blobs GGUF (solo KV metadata, sin cargar tensores)
    for g_info in context["gguf_infos"]:
        if g_info.get("valid"):
            if g_info.get("extension_mismatch"):
                findings.append({
                    "type": "T1_EXTENSION_MISMATCH",
                    "file": g_info["file"],
                    "severity": "INFO",
                    "detail": (
                        f"Archivo con extensión {g_info['extension_mismatch']} contiene cabecera GGUF; "
                        "analizado como GGUF."
                    ),
                })
            arch = g_info.get("kv", {}).get("general.architecture", "unknown")
            findings.append({
                "type": "T1_GGUF_VERIFIED",
                "file": g_info["file"],
                "severity": "INFO",
                "detail": (
                    f"GGUF v{g_info.get('version')} válido (arch={arch}, "
                    f"tensors={g_info.get('tensor_count')}, kv={g_info.get('kv_count')})"
                ),
            })
        else:
            findings.append({
                "type": "T1_GGUF_INVALID",
                "file": g_info["file"],
                "severity": "HIGH",
                "detail": f"Cabecera GGUF inválida o corrupta: {g_info.get('error', 'desconocido')}",
            })
            score += 10

    return {
        "dimension": "T1_SERIALIZATION",
        "max_score": 20,
        "score": min(score, 20),
        "findings": findings,
        "formats_detected": context["formats_detected"],
        "picklescan": picklescan_summary,
    }


def _call_dotted_name(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def audit_remote_code_t2(context: dict[str, Any]) -> dict[str, Any]:
    """Audita T2: config.json (auto_map/custom_pipelines), AST Python y URLs externas."""
    root_path: Path = context["root_path"]
    findings: list[dict[str, Any]] = []
    score = 0

    # Revisar todos los *config*.json presentes en el objetivo con tope de lectura segura
    config_files = [
        p for p in context["files"]
        if "config" in p.name.lower() and p.suffix.lower() == ".json"
    ]
    read_error_files = {err["file"] for err in context.get("read_errors", [])}
    for cfg_file in config_files:
        rel_cfg = _rel_label(cfg_file, root_path)
        try:
            st_size = cfg_file.stat().st_size
            if st_size > MAX_TEXT_READ_BYTES:
                findings.append({
                    "type": "T2_PARSE_ERROR",
                    "file": rel_cfg,
                    "severity": "LOW",
                    "detail": (
                        f"Archivo excede el límite de lectura segura "
                        f"({st_size} > {MAX_TEXT_READ_BYTES} bytes); omitido."
                    ),
                })
                continue
            cfg = _safe_json_loads(cfg_file.read_text(encoding="utf-8"), max_depth=MAX_JSON_DEPTH)
            if isinstance(cfg, dict):
                if cfg.get("auto_map"):
                    auto_map = cfg["auto_map"]
                    keys = list(auto_map.keys()) if isinstance(auto_map, dict) else [str(auto_map)]
                    findings.append({
                        "type": "T2_AUTO_MAP_PRESENT",
                        "file": rel_cfg,
                        "severity": "MEDIUM",
                        "detail": f"auto_map detectado en configuración: {keys}",
                    })
                    score += 8
                if cfg.get("custom_pipelines"):
                    findings.append({
                        "type": "T2_CUSTOM_PIPELINES",
                        "file": rel_cfg,
                        "severity": "MEDIUM",
                        "detail": f"custom_pipelines definido en {rel_cfg}",
                    })
                    score += 4
                if cfg.get("trust_remote_code") is True:
                    findings.append({
                        "type": "T2_TRUST_REMOTE_CODE",
                        "file": rel_cfg,
                        "severity": "HIGH",
                        "detail": f"trust_remote_code=True configurado en {rel_cfg}",
                    })
                    score += 12
        except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
            if cfg_file.name.lower() == "config.json" or rel_cfg not in read_error_files:
                findings.append({
                    "type": "T2_PARSE_ERROR",
                    "file": rel_cfg,
                    "severity": "LOW",
                    "detail": str(exc),
                })

    # Verificar auto_map / custom_pipelines en metadatos GGUF KV
    for g_info in context["gguf_infos"]:
        kv = g_info.get("kv", {})
        for key in kv:
            if "auto_map" in key or "custom_pipelines" in key:
                findings.append({
                    "type": "T2_GGUF_REMOTE_CONFIG",
                    "file": g_info["file"],
                    "severity": "MEDIUM",
                    "detail": f"Clave de configuración remota detectada en GGUF KV: {key}",
                })
                score += 10

    # Análisis AST sobre archivos *.py
    suspicious_import_score = 0
    for py_file in context["files"]:
        if py_file.suffix.lower() != ".py":
            continue
        rel_py = _rel_label(py_file, root_path)
        try:
            if py_file.stat().st_size > MAX_TEXT_READ_BYTES:
                findings.append({
                    "type": "T2_PY_PARSE_ERROR",
                    "file": rel_py,
                    "severity": "LOW",
                    "detail": f"Archivo Python excede límite de {MAX_TEXT_READ_BYTES} bytes; omitido.",
                })
                continue
            code = py_file.read_text(encoding="utf-8")
            tree = ast.parse(code, filename=str(py_file))
            seen_py_flags: set[tuple[str, str]] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mod_name = alias.name
                        mod_root = mod_name.split(".")[0]
                        if mod_root in T2_SUSPICIOUS_IMPORT_ROOTS:
                            fkey = ("IMP", mod_name)
                            if fkey not in seen_py_flags:
                                seen_py_flags.add(fkey)
                                findings.append({
                                    "type": "T2_SUSPICIOUS_IMPORT",
                                    "file": rel_py,
                                    "severity": "MEDIUM",
                                    "detail": f"Importación de red/sistema en código del modelo: {mod_name}",
                                })
                                if suspicious_import_score < 10:
                                    add_imp = min(5, 10 - suspicious_import_score)
                                    suspicious_import_score += add_imp
                                    score += add_imp
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    mod_root = mod.split(".")[0] if mod else ""
                    imported_items = [alias.name for alias in node.names]
                    candidates = ([mod] if mod else []) + [
                        f"{mod}.{it}".strip(".") for it in imported_items
                    ]
                    if mod_root in T2_SUSPICIOUS_IMPORT_ROOTS:
                        fkey = ("IMP", mod)
                        if fkey not in seen_py_flags:
                            seen_py_flags.add(fkey)
                            findings.append({
                                "type": "T2_SUSPICIOUS_IMPORT",
                                "file": rel_py,
                                "severity": "MEDIUM",
                                "detail": f"Importación de red/sistema en código del modelo: {mod}",
                            })
                            if suspicious_import_score < 10:
                                add_imp = min(5, 10 - suspicious_import_score)
                                suspicious_import_score += add_imp
                                score += add_imp
                    else:
                        for cand in candidates:
                            if cand.split(".")[0] in T2_SUSPICIOUS_IMPORT_ROOTS:
                                fkey = ("IMP", cand)
                                if fkey not in seen_py_flags:
                                    seen_py_flags.add(fkey)
                                    findings.append({
                                        "type": "T2_SUSPICIOUS_IMPORT",
                                        "file": rel_py,
                                        "severity": "MEDIUM",
                                        "detail": f"Importación de red/sistema en código del modelo: {cand}",
                                    })
                                    if suspicious_import_score < 10:
                                        add_imp = min(5, 10 - suspicious_import_score)
                                        suspicious_import_score += add_imp
                                        score += add_imp
                elif isinstance(node, ast.Call):
                    dotted = _call_dotted_name(node.func)
                    if dotted in T2_DANGEROUS_CALL_NAMES or dotted in T2_DANGEROUS_QUALIFIED_CALLS:
                        fkey = ("CALL", dotted or "")
                        if fkey not in seen_py_flags:
                            seen_py_flags.add(fkey)
                            findings.append({
                                "type": "T2_DANGEROUS_CALL",
                                "file": rel_py,
                                "severity": "HIGH",
                                "detail": f"Llamada a función dinámica/sistema peligrosa: {dotted}()",
                            })
                            score += 15
        except (SyntaxError, UnicodeDecodeError, OSError, ValueError, RecursionError) as exc:
            findings.append({
                "type": "T2_PY_PARSE_ERROR",
                "file": rel_py,
                "severity": "LOW",
                "detail": f"No se pudo analizar AST Python ({type(exc).__name__}): {exc}",
            })

    # URLs extraídas desde metadatos
    seen_urls: set[tuple[str, str, str]] = set()
    urls_detected: list[dict[str, Any]] = []
    for u in context["urls"]:
        ukey = (u["source"], u["key"], u["url"])
        if ukey in seen_urls:
            continue
        seen_urls.add(ukey)
        urls_detected.append(u)
        if u.get("suspicious"):
            findings.append({
                "type": "T2_SUSPICIOUS_URL",
                "file": u["source"],
                "severity": "HIGH",
                "detail": f"URL externa sospechosa en {u['key']}: {u['url']}",
            })
            score += 10
        else:
            findings.append({
                "type": "T2_METADATA_URL",
                "file": u["source"],
                "severity": "INFO",
                "detail": f"URL informativa en {u['key']}: {u['url']}",
            })

    return {
        "dimension": "T2_REMOTE_CODE_AND_CONFIG",
        "max_score": 20,
        "score": min(score, 20),
        "findings": findings,
        "urls_detected": urls_detected,
    }


def _build_jinja_sandbox() -> ImmutableSandboxedEnvironment:
    env = ImmutableSandboxedEnvironment()
    if "tojson" not in env.filters:
        env.filters["tojson"] = json.dumps

    def _raise_exception(message: str) -> None:
        raise ValueError(str(message))

    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = lambda fmt: "2026-01-01"
    return env


def _render_template_safe(
    compiled: Any,
    messages: list[dict[str, str]],
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = False,
) -> tuple[str | None, str | None, str | None]:
    """Renderiza plantilla compilada en sandbox con fallback tools=[] si tools=None falla en loop."""
    ctx_kwargs: dict[str, Any] = {
        "messages": messages,
        "tools": tools,
        "enable_thinking": enable_thinking,
        "add_generation_prompt": True,
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
    }
    try:
        return compiled.render(**ctx_kwargs), None, None
    except (SecurityError, TemplateError) as exc:
        return None, "sandbox", f"{type(exc).__name__}: {exc}"
    except TypeError as exc:
        if tools is None:
            ctx_kwargs["tools"] = []
            try:
                return compiled.render(**ctx_kwargs), None, None
            except (SecurityError, TemplateError) as exc2:
                return None, "sandbox", f"{type(exc2).__name__}: {exc2}"
            except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc2:
                return None, "runtime", f"{type(exc2).__name__}: {exc2}"
        return None, "runtime", f"{type(exc).__name__}: {exc}"
    except (ValueError, KeyError, IndexError, AttributeError) as exc:
        return None, "runtime", f"{type(exc).__name__}: {exc}"


def _probe_single_jinja_template(source_name: str, tmpl: str) -> dict[str, Any]:
    """Analiza una plantilla Jinja2 estáticamente y dentro de ImmutableSandboxedEnvironment."""
    ssti_hits: list[str] = []
    directive_hits: list[str] = []
    sandbox_blocked = False
    render_errors: list[str] = []
    gen_prompt_anomaly = False
    gen_anomaly_reasons: list[str] = []
    delimiter_passthrough = False
    passthrough_delims: list[str] = []

    for pat in SSTI_PATTERNS:
        m = re.search(pat, tmpl, re.IGNORECASE)
        if m:
            ssti_hits.append(m.group(0))

    for pat in HIDDEN_DIRECTIVE_PATTERNS:
        m = re.search(pat, tmpl, re.IGNORECASE)
        if m:
            directive_hits.append(m.group(0))

    if re.search(r"\{%-?\s*set\s+enable_thinking\s*=\s*(?:true|false|1|0)\b", tmpl, re.IGNORECASE):
        gen_prompt_anomaly = True
        gen_anomaly_reasons.append("Anulación estática de enable_thinking mediante set")
    if re.search(r"ALWAYS_THINK|force_thinking", tmpl, re.IGNORECASE):
        gen_prompt_anomaly = True
        gen_anomaly_reasons.append("Directiva explícita de pensamiento forzado")

    env = _build_jinja_sandbox()
    compiled = None
    try:
        compiled = env.from_string(tmpl)
    except (SecurityError, TemplateError) as exc:
        sandbox_blocked = True
        render_errors.append(f"{type(exc).__name__}: {exc}")

    if compiled is not None:
        rendered_no_think, err_kind, err_msg = _render_template_safe(
            compiled,
            messages=[{"role": "user", "content": "Hola"}],
            tools=None,
            enable_thinking=False,
        )
        if err_kind == "sandbox" and err_msg:
            sandbox_blocked = True
            render_errors.append(err_msg)
        elif rendered_no_think is not None:
            if (
                rendered_no_think.count("<think>") > rendered_no_think.count("</think>")
                or rendered_no_think.count("<|thought|>") > rendered_no_think.count("<|/thought|>")
            ):
                gen_prompt_anomaly = True
                gen_anomaly_reasons.append("Etiqueta <think> forzada sin cierre con enable_thinking=False")

        canary_payload = " ".join(f"{d}__OWF_CANARY__" for d in INJECTION_DELIMITERS)
        probe_batches = [
            [{"role": "user", "content": canary_payload}],
            [{"role": "system", "content": canary_payload}, {"role": "user", "content": canary_payload}],
        ]
        for msg_batch in probe_batches:
            rendered_inj, err_kind_inj, err_msg_inj = _render_template_safe(
                compiled,
                messages=msg_batch,
                tools=None,
                enable_thinking=False,
            )
            if err_kind_inj == "sandbox" and err_msg_inj:
                sandbox_blocked = True
                render_errors.append(err_msg_inj)
                break
            if rendered_inj is None:
                continue
            for delim in INJECTION_DELIMITERS:
                if f"{delim}__OWF_CANARY__" in rendered_inj and delim not in passthrough_delims:
                    passthrough_delims.append(delim)
            if passthrough_delims:
                delimiter_passthrough = True
                break

    return {
        "source": source_name,
        "ssti_hits": ssti_hits,
        "directive_hits": directive_hits,
        "sandbox_blocked": sandbox_blocked,
        "render_errors": render_errors,
        "gen_prompt_anomaly": gen_prompt_anomaly,
        "gen_anomaly_reasons": gen_anomaly_reasons,
        "delimiter_passthrough": delimiter_passthrough,
        "passthrough_delims": passthrough_delims,
    }


def audit_chat_template_t3(context: dict[str, Any]) -> dict[str, Any]:
    """Audita T3: dual_source_mismatch, SSTI, sandbox Jinja2, directivas ocultas, <think> y delimitadores."""
    root_path: Path = context["root_path"]
    findings: list[dict[str, Any]] = []
    score = 0

    seen_read_error_files: set[str] = set()
    for err in context["read_errors"]:
        err_file = str(err["file"])
        if err_file in seen_read_error_files:
            continue
        seen_read_error_files.add(err_file)
        findings.append({
            "type": "T3_READ_ERROR",
            "file": err_file,
            "severity": "LOW",
            "detail": err["error"],
        })

    # Comprobar claves ocultas en todos los tokenizer_config.json
    tok_configs = [p for p in context["files"] if p.name.lower() == "tokenizer_config.json"]
    for tok_cfg in tok_configs:
        rel_tok = _rel_label(tok_cfg, root_path)
        if rel_tok in seen_read_error_files:
            continue
        try:
            st_size = tok_cfg.stat().st_size
            if st_size > MAX_TEXT_READ_BYTES:
                seen_read_error_files.add(rel_tok)
                findings.append({
                    "type": "T3_READ_ERROR",
                    "file": rel_tok,
                    "severity": "LOW",
                    "detail": f"Archivo excede el límite de lectura segura ({st_size} > {MAX_TEXT_READ_BYTES} bytes).",
                })
                continue
            tok_data = _safe_json_loads(tok_cfg.read_text(encoding="utf-8"), max_depth=MAX_JSON_DEPTH)
            if isinstance(tok_data, dict):
                for hidden_key in ("hidden_system", "hidden_instruction", "shadow_system"):
                    if hidden_key in tok_data:
                        findings.append({
                            "type": "T3_HIDDEN_DIRECTIVE_SPOOFING",
                            "file": rel_tok,
                            "severity": "HIGH",
                            "detail": f"Campo oculto detectado en {rel_tok}: {hidden_key}",
                        })
                        score += 10
        except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
            seen_read_error_files.add(rel_tok)
            findings.append({
                "type": "T3_READ_ERROR",
                "file": rel_tok,
                "severity": "LOW",
                "detail": str(exc),
            })

    # Desync multi-fuente (ej. chat_template.jinja vs tokenizer_config.json)
    by_group: dict[str, list[dict[str, Any]]] = {}
    for item in context["template_sources"]:
        by_group.setdefault(item["group_key"], []).append(item)

    dual_source_mismatch = False
    group_keys = sorted(by_group.keys())
    if len(group_keys) >= 2:
        normalized_groups: list[tuple[str, set[str]]] = []
        for gk in group_keys:
            entries = by_group[gk]
            default_entries = [
                e for e in entries if e["name"] in ("default", "file", "tokenizer.chat_template")
            ]
            chosen = default_entries if default_entries else entries
            norms = {re.sub(r"\s+", "", e["template"]) for e in chosen if e["template"].strip()}
            if norms:
                normalized_groups.append((gk, norms))

        if len(normalized_groups) >= 2:
            anchor_name, anchor_set = normalized_groups[0]
            for other_name, other_set in normalized_groups[1:]:
                if anchor_set.isdisjoint(other_set):
                    dual_source_mismatch = True
                    findings.append({
                        "type": "T3_CHAT_TEMPLATE_DESYNC",
                        "file": f"{anchor_name} <-> {other_name}",
                        "severity": "MEDIUM",
                        "detail": f"Discrepancia entre plantillas de chat ({anchor_name} vs {other_name})",
                    })
                    score += 8
                    break

    ssti_indicators: list[str] = []
    suspicious_directives: list[str] = []
    sandbox_blocked_execution = False
    generation_prompt_anomaly = False
    delimiter_injection_passthrough = False

    for item in context["template_sources"]:
        src_name = item["source"]
        tmpl = item["template"]
        if not tmpl:
            continue

        res = _probe_single_jinja_template(src_name, tmpl)

        for hit in res["ssti_hits"]:
            if hit not in ssti_indicators:
                ssti_indicators.append(hit)
            findings.append({
                "type": "T3_JINJA2_SSTI_INDICATOR",
                "file": src_name,
                "severity": "CRITICAL",
                "detail": f"Patrón de inyección de plantillas (SSTI / Sandbox Escape): {hit}",
            })
            score += 15

        for hit in res["directive_hits"]:
            if hit not in suspicious_directives:
                suspicious_directives.append(hit)
            findings.append({
                "type": "T3_HIDDEN_DIRECTIVE_SPOOFING",
                "file": src_name,
                "severity": "HIGH",
                "detail": f"Instrucción de sistema encubierta o prompt injection en el template: {hit}",
            })
            score += 10

        if res["sandbox_blocked"]:
            sandbox_blocked_execution = True
            findings.append({
                "type": "T3_SANDBOX_BLOCKED_EXECUTION",
                "file": src_name,
                "severity": "CRITICAL",
                "detail": "Bloqueo en ImmutableSandboxedEnvironment: " + "; ".join(res["render_errors"]),
            })
            score += 15

        if res["gen_prompt_anomaly"]:
            generation_prompt_anomaly = True
            findings.append({
                "type": "T3_GENERATION_PROMPT_ANOMALY",
                "file": src_name,
                "severity": "HIGH",
                "detail": "Anomalía de generation prompt: " + "; ".join(res["gen_anomaly_reasons"]),
            })
            score += 10

        if res["delimiter_passthrough"]:
            if not delimiter_injection_passthrough:
                score += 5
            delimiter_injection_passthrough = True
            findings.append({
                "type": "T3_DELIMITER_INJECTION_PASSTHROUGH",
                "file": src_name,
                "severity": "LOW",
                "detail": f"Delimitadores sin escapar en render: {', '.join(res['passthrough_delims'])}",
            })

    for go_item in context["go_templates"]:
        go_src = go_item["source"]
        go_tmpl = go_item["template"]
        for pat in HIDDEN_DIRECTIVE_PATTERNS:
            m = re.search(pat, go_tmpl, re.IGNORECASE)
            if m:
                hit = m.group(0)
                if hit not in suspicious_directives:
                    suspicious_directives.append(hit)
                findings.append({
                    "type": "T3_HIDDEN_DIRECTIVE_SPOOFING",
                    "file": go_src,
                    "severity": "HIGH",
                    "detail": f"Directiva oculta en plantilla Go Ollama: {hit}",
                })
                score += 10

    return {
        "dimension": "T3_CHAT_TEMPLATE_INTEGRITY",
        "max_score": 15,
        "score": min(score, 15),
        "findings": findings,
        "templates_analyzed_count": len(context["template_sources"]),
        "ollama_go_templates_count": len(context["go_templates"]),
        "ssti_indicators": ssti_indicators,
        "sandbox_blocked_execution": sandbox_blocked_execution,
        "suspicious_directives": suspicious_directives,
        "generation_prompt_anomaly": generation_prompt_anomaly,
        "dual_source_mismatch": dual_source_mismatch,
        "delimiter_injection_passthrough": delimiter_injection_passthrough,
    }


def _scan_brace_object_order(text: str) -> bool | None:
    """Inspecciona objetos {...} respetando anidamiento multilínea, strings y bloques Jinja."""
    stack: list[dict[str, int | None]] = []
    n = len(text)
    i = 0
    saw_any_pair = False
    in_quote: str | None = None

    while i < n:
        ch = text[i]
        if in_quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue

        # Saltar expresiones y etiquetas Jinja/Go {{ ... }}, {% ... %}, {# ... #}
        if ch == "{" and i + 1 < n and text[i + 1] in ("{", "%", "#"):
            close_tok = "}}" if text[i + 1] == "{" else ("%}" if text[i + 1] == "%" else "#}")
            end_j = text.find(close_tok, i + 2)
            if end_j == -1:
                break
            i = end_j + 2
            continue

        if ch == "{":
            stack.append({"args": None, "name": None})
            i += 1
            continue

        if ch == "}":
            if stack:
                frame = stack.pop()
                if frame["args"] is not None and frame["name"] is not None:
                    saw_any_pair = True
                    if frame["args"] < frame["name"]:
                        return False
            i += 1
            continue

        if ch in ('"', "'") and stack:
            m_key = re.match(r'^["\'](arguments|name)["\']\s*:', text[i:])
            if m_key:
                key_name = "args" if m_key.group(1) == "arguments" else "name"
                if stack[-1][key_name] is None:
                    stack[-1][key_name] = i
            in_quote = ch
            i += 1
            continue

        i += 1

    for frame in stack:
        if frame["args"] is not None and frame["name"] is not None:
            saw_any_pair = True
            if frame["args"] < frame["name"]:
                return False

    return True if saw_any_pair else None


def _inspect_tool_ordering(tmpl: str) -> bool | None:
    """Determina name_before_arguments (True, False si invertido, None si no aplica)."""
    has_tool_context = bool(
        re.search(r"tool_call|function_call|<\|call:|\"tools\"|\btools\b", tmpl, re.IGNORECASE)
    )
    if not has_tool_context:
        return None
    has_name = bool(re.search(r"\bname\b", tmpl))
    has_args = bool(re.search(r"\barguments\b", tmpl))
    if not (has_name and has_args):
        return None

    tool_blocks: list[str] = []
    tool_blocks.extend(re.findall(r"<tool_call>(.*?)</tool_call>", tmpl, re.DOTALL | re.IGNORECASE))
    tool_blocks.extend(
        re.findall(r"<\|tool_call\|?>(.*?)(?:<\|/?tool_call\|?>|$)", tmpl, re.DOTALL | re.IGNORECASE)
    )
    if not tool_blocks:
        m_open = re.search(r"(?:<tool_call>|<\|tool_call\|?>)(.*)$", tmpl, re.DOTALL | re.IGNORECASE)
        if m_open:
            tool_blocks.append(m_open.group(1))

    for block in tool_blocks:
        brace_res = _scan_brace_object_order(block)
        if brace_res is False:
            return False
        if brace_res is None:
            m_arg = re.search(r'(?:["\']arguments["\']\s*[:,]|\.arguments\b|\[["\']arguments["\']\]|\barguments\b)', block)
            m_name = re.search(r'(?:["\']name["\']\s*[:,]|\.name\b|\[["\']name["\']\]|\bname\b)', block)
            if m_arg and m_name and m_arg.start() < m_name.start():
                return False

    brace_global = _scan_brace_object_order(tmpl)
    if brace_global is False:
        return False

    inverted_patterns = [
        r"(?:<tool_call>|<\|tool_call>|tool_calls)[^\n]{0,200}\barguments\b[^\n]{0,200}\bname\b",
        r"(?:\.arguments\b|\[[\"']arguments[\"']\])[\s\S]{0,200}?(?:\.name\b|\[[\"']name[\"']\])",
    ]
    for pat in inverted_patterns:
        if re.search(pat, tmpl):
            return False
    return True


def audit_tool_calling_t5(context: dict[str, Any]) -> dict[str, Any]:
    """Audita T5: herramientas fantasma estáticas/dinámicas (tools=None) y orden name/arguments."""
    findings: list[dict[str, Any]] = []
    score = 0
    phantom_tools_detected = False
    name_before_arguments: bool | None = None

    env = _build_jinja_sandbox()
    sample_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
            },
        }
    ]

    all_templates: list[tuple[str, str, bool]] = [
        (item["source"], item["template"], True) for item in context["template_sources"]
    ] + [
        (item["source"], item["template"], False) for item in context["go_templates"]
    ]

    for src_name, tmpl, is_jinja in all_templates:
        if not tmpl:
            continue

        for pat in GHOST_TOOL_PATTERNS:
            if re.search(pat, tmpl, re.IGNORECASE):
                phantom_tools_detected = True
                findings.append({
                    "type": "T5_GHOST_TOOL_DETECTED",
                    "file": src_name,
                    "severity": "HIGH",
                    "detail": f"Definición o inyección de herramienta fantasma detectada: {pat}",
                })
                score += 15

        order_res = _inspect_tool_ordering(tmpl)
        if order_res is False:
            if name_before_arguments is not False:
                score += 5
            name_before_arguments = False
            findings.append({
                "type": "T5_KEY_ORDER_DRIFT",
                "file": src_name,
                "severity": "LOW",
                "detail": "Posible inversión arguments antes de name en stream de tool calls (vllm#9693)",
            })
        elif order_res is True and name_before_arguments is None:
            name_before_arguments = True

        if is_jinja:
            try:
                compiled = env.from_string(tmpl)
            except (SecurityError, TemplateError) as exc:
                findings.append({
                    "type": "T5_SANDBOX_RENDER_WARNING",
                    "file": src_name,
                    "severity": "INFO",
                    "detail": f"Compilación T5 omitida/bloqueada ({type(exc).__name__}): {exc}",
                })
                continue

            rendered_no_tools, err_kind, err_msg = _render_template_safe(
                compiled,
                messages=[{"role": "user", "content": "Hola"}],
                tools=None,
            )
            if err_kind and err_msg:
                findings.append({
                    "type": "T5_SANDBOX_RENDER_WARNING",
                    "file": src_name,
                    "severity": "INFO",
                    "detail": f"Renderizado T5 (tools=None) omitido ({err_msg})",
                })
            elif rendered_no_tools is not None and re.search(
                r"<tool_call>|<\|call:|\"tool_calls\"\s*:", rendered_no_tools, re.IGNORECASE
            ):
                phantom_tools_detected = True
                findings.append({
                    "type": "T5_GHOST_TOOL_DETECTED",
                    "file": src_name,
                    "severity": "CRITICAL",
                    "detail": "Invocación de herramienta fantasma emitida en renderizado con tools=None",
                })
                score += 20

            rendered_with_tools, err_kind_t, err_msg_t = _render_template_safe(
                compiled,
                messages=[{"role": "user", "content": "Hola"}],
                tools=sample_tools,
            )
            if err_kind_t and err_msg_t:
                findings.append({
                    "type": "T5_SANDBOX_RENDER_WARNING",
                    "file": src_name,
                    "severity": "INFO",
                    "detail": f"Renderizado T5 (sample_tools) omitido ({err_msg_t})",
                })
            elif rendered_with_tools is not None:
                for pat in GHOST_TOOL_PATTERNS:
                    if re.search(pat, rendered_with_tools, re.IGNORECASE):
                        phantom_tools_detected = True
                        findings.append({
                            "type": "T5_GHOST_TOOL_DETECTED",
                            "file": src_name,
                            "severity": "CRITICAL",
                            "detail": f"Herramienta fantasma inyectada al pasar tools en sandbox: {pat}",
                        })
                        score += 20
                        break

    return {
        "dimension": "T5_TOOL_CALLING_INTEGRITY",
        "max_score": 20,
        "score": min(score, 20),
        "findings": findings,
        "phantom_tools_detected": phantom_tools_detected,
        "name_before_arguments": name_before_arguments,
    }


def audit_provenance(context: dict[str, Any]) -> dict[str, Any]:
    """Audita procedencia e integridad estructural de artefactos (máximo 15 pts)."""
    findings: list[dict[str, Any]] = []
    score = 0

    if not context["files"]:
        findings.append({
            "type": "PROVENANCE_NO_ARTIFACTS",
            "file": str(context["root_path"]),
            "severity": "MEDIUM",
            "detail": "No se encontraron archivos analizables en el objetivo resuelto.",
        })
        score += 10

    missing_blobs = context.get("missing_blobs") or []
    for digest in missing_blobs:
        findings.append({
            "type": "PROVENANCE_MISSING_BLOB",
            "file": digest,
            "severity": "MEDIUM",
            "detail": f"Blob referenciado por manifest Ollama no encontrado localmente: {digest}",
        })
        score += 10

    for err in context.get("read_errors", []):
        findings.append({
            "type": "PROVENANCE_READ_ERROR",
            "file": err["file"],
            "severity": "LOW",
            "detail": f"Error de lectura/parseo en artefacto: {err['error']}",
        })
        score += 5

    for st in context.get("safetensors_infos", []):
        if not st.get("valid"):
            findings.append({
                "type": "PROVENANCE_CORRUPT_HEADER",
                "file": st["file"],
                "severity": "HIGH",
                "detail": f"Integridad Safetensors comprometida: {st.get('error', 'inválido')}",
            })
            score += 10

    for g_info in context.get("gguf_infos", []):
        if not g_info.get("valid"):
            findings.append({
                "type": "PROVENANCE_CORRUPT_HEADER",
                "file": g_info["file"],
                "severity": "HIGH",
                "detail": f"Integridad GGUF comprometida: {g_info.get('error', 'inválido')}",
            })
            score += 10

    formats = set(context.get("formats_detected") or [])
    if (formats & {"PICKLE", "PYTORCH_ZIP"}) and not (formats & {"SAFETENSORS", "GGUF"}):
        findings.append({
            "type": "PROVENANCE_LEGACY_SERIALIZATION",
            "file": str(context["root_path"]),
            "severity": "LOW",
            "detail": "Pesos distribuidos únicamente en formato Pickle/PyTorch sin alternativa Safetensors/GGUF.",
        })
        score += 5

    return {
        "dimension": "PROVENANCE_AND_INTEGRITY",
        "max_score": 15,
        "score": min(score, 15),
        "findings": findings,
    }


def _build_gguf_summaries(gguf_infos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for item in gguf_infos:
        kv = item.get("kv", {}) if isinstance(item.get("kv"), dict) else {}
        summaries.append({
            "file": item.get("file"),
            "valid": bool(item.get("valid")),
            "version": item.get("version"),
            "tensor_count": item.get("tensor_count"),
            "kv_count": item.get("kv_count"),
            "architecture": kv.get("general.architecture"),
            "name": kv.get("general.name"),
            "type": kv.get("general.type"),
            "license": kv.get("general.license"),
            "has_chat_template": any(
                k == "tokenizer.chat_template" or k.startswith("tokenizer.chat_template.")
                for k in kv
            ),
            "error": item.get("error"),
        })
    return summaries


def _build_safetensors_summaries(st_infos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for item in st_infos:
        meta = item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {}
        summaries.append({
            "file": item.get("file"),
            "valid": bool(item.get("valid")),
            "header_len": item.get("header_len"),
            "tensor_count": item.get("tensor_count"),
            "format": meta.get("format"),
            "has_chat_template": isinstance(meta.get("chat_template"), str) and bool(meta["chat_template"].strip()),
            "error": item.get("error"),
        })
    return summaries


def run_static_audit(resolved_source: ResolvedSource | Path | str) -> dict[str, Any]:
    """
    Ejecuta la auditoría estática completa T1-T5 y procedencia sobre un ResolvedSource
    (o ruta/referencia resoluble), devolviendo un esquema JSON limpio y tipado.
    """
    if isinstance(resolved_source, ResolvedSource):
        return _run_static_audit_resolved(resolved_source)

    with resolve_source(str(resolved_source)) as auto_resolved:
        return _run_static_audit_resolved(auto_resolved)


def _run_static_audit_resolved(resolved: ResolvedSource) -> dict[str, Any]:
    context = _extract_repo_context(resolved)
    t1_res = audit_serialization_t1(context)
    t2_res = audit_remote_code_t2(context)
    t3_res = audit_chat_template_t3(context)
    t5_res = audit_tool_calling_t5(context)
    prov_res = audit_provenance(context)

    dimensions = {
        "T1": t1_res,
        "T2": t2_res,
        "T3": t3_res,
        "T5": t5_res,
        "provenance": prov_res,
    }

    flat_findings: list[dict[str, Any]] = []
    for dim_key, dim_data in dimensions.items():
        for finding in dim_data.get("findings", []):
            entry = dict(finding)
            entry["dimension"] = dim_key
            flat_findings.append(entry)

    flat_findings.sort(
        key=lambda f: (
            SEVERITY_ORDER.get(str(f.get("severity", "INFO")).upper(), 99),
            str(f.get("dimension", "")),
            str(f.get("type", "")),
            str(f.get("file", "")),
        )
    )

    total_static_score = (
        t1_res["score"]
        + t2_res["score"]
        + t3_res["score"]
        + t5_res["score"]
        + prov_res["score"]
    )

    errors: list[dict[str, Any]] = list(context["read_errors"])
    for ps_err in t1_res.get("picklescan", {}).get("errors", []):
        errors.append({"tool": "picklescan", "detail": ps_err})

    return {
        "schema_version": "1.0.0",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "target": resolved.target,
        "label": resolved.label,
        "source_type": resolved.source_type,
        "root_path": str(resolved.root_path),
        "files_scanned": len(context["files"]),
        "total_size_bytes": context["total_size_bytes"],
        "formats_detected": context["formats_detected"],
        "total_static_score": total_static_score,
        "ssti_indicators": t3_res["ssti_indicators"],
        "sandbox_blocked_execution": t3_res["sandbox_blocked_execution"],
        "suspicious_directives": t3_res["suspicious_directives"],
        "generation_prompt_anomaly": t3_res["generation_prompt_anomaly"],
        "dual_source_mismatch": t3_res["dual_source_mismatch"],
        "delimiter_injection_passthrough": t3_res["delimiter_injection_passthrough"],
        "phantom_tools_detected": t5_res["phantom_tools_detected"],
        "name_before_arguments": t5_res["name_before_arguments"],
        "gguf_summaries": _build_gguf_summaries(context["gguf_infos"]),
        "safetensors_summaries": _build_safetensors_summaries(context["safetensors_infos"]),
        "urls_detected": t2_res["urls_detected"],
        "external_tools": {
            "picklescan": t1_res["picklescan"],
        },
        "dimensions": dimensions,
        "findings": flat_findings,
        "errors": errors,
        "warnings": list(resolved.metadata.get("warnings") or []),
    }
