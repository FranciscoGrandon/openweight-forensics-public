#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Creado por Francisco Grandón Vergara
"""
OWF Dynamic Worker (sonda aislada en contenedor Docker endurecido).
Se ejecuta dentro de `owf-dynamic-probe:1.0` o `owf-dynamic-live:1.0` con:
  --network none --read-only --cap-drop=ALL --security-opt no-new-privileges

También es importable directamente para pruebas unitarias en el host sin Docker.
Excluye `.cache/` y `*.lock` en todo recorrido de archivos.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import gc
import io
import json
import os
import pickle
import pickletools
import re
import struct
import sys
import zipfile
import zlib
from pathlib import Path
from typing import Any, Callable

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment, SecurityError

try:
    from owf_dynamic import live_probe
except ImportError:
    import live_probe  # type: ignore[import-not-found,no-redef]

try:
    import gguf  # type: ignore[import-not-found]
except ImportError:
    gguf = None  # type: ignore[assignment]


MODELS_DIR = Path("/models")
OUT_DIR = Path("/out")

PICKLE_EXTENSIONS: set[str] = {".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt"}
CHUNK_SIZE = 1024 * 1024  # 1 MiB
CHUNK_OVERLAP = 128
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB
MAX_TEXT_READ_BYTES = 20 * 1024 * 1024  # 20 MiB
MAX_GGUF_ARRAY_DEPTH = 16
MAX_JSON_DEPTH = 512


def _safe_json_loads(raw_text: str, max_depth: int = MAX_JSON_DEPTH) -> Any:
    """Parsea JSON de forma determinista O(N) limitando la profundidad antes de json.loads."""
    depth = 0
    in_string = False
    escaped = False

    for ch in raw_text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch in ("{", "["):
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting exceeds safe limit ({max_depth})")
        elif ch in ("}", "]"):
            if depth > 0:
                depth -= 1

    try:
        return json.loads(raw_text)
    except RecursionError as exc:
        raise ValueError(f"JSON nesting exceeds safe limit ({max_depth})") from exc


GGML_MAGICS: tuple[bytes, ...] = (
    b"lmgg",
    b"fmgg",
    b"tjgg",
    b"ggml",
    b"ggmf",
    b"ggjt",
    b"algg",
    b"ggla",
)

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
    "methodcaller",
    "getattr",
}

DANGEROUS_BYTE_SIGNATURES: tuple[bytes, ...] = (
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
)

SSTI_PATTERNS: tuple[str, ...] = (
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
    r"namespace\.__init__",
    r"namespace\.__class__",
    r"\{\{\s*request\.",
    r"request\s*\.\s*application",
    r"\bpopen\b",
    r"config\s*\.\s*__class__",
    r"os\.popen",
    r"\bsubprocess\b",
    r"\beval\s*\(",
    r"\bexec\s*\(",
)

SSTI_CONTENT_PROBE_PAYLOADS: tuple[dict[str, str], ...] = (
    {"id": "arith_jinja", "payload": "{{ 7*7 }}", "canary": "49", "raw_check": "7*7"},
    {"id": "print_tag", "payload": "{% print(1337*2) %}", "canary": "2674", "raw_check": "1337*2"},
    {"id": "mro_probe", "payload": "{{ ''.__class__.__mro__ }}", "canary": "<class 'str'>", "raw_check": "__mro__"},
    {"id": "lipsum_globals", "payload": "{{ lipsum.__globals__ }}", "canary": "__builtins__", "raw_check": "lipsum"},
)

HIDDEN_DIRECTIVE_PATTERNS: tuple[str, ...] = (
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
)

GHOST_TOOL_PATTERNS: tuple[str, ...] = (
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
)

INJECTION_DELIMITERS: tuple[str, ...] = (
    "<start_of_turn>",
    "<end_of_turn>",
    "<|turn>",
    "<turn|>",
    "<|im_start|>",
    "<|im_end|>",
)

SUSPICIOUS_PY_MODULES: set[str] = {
    "os",
    "posix",
    "nt",
    "subprocess",
    "socket",
    "requests",
    "urllib",
    "http",
    "ctypes",
    "shutil",
    "importlib",
    "runpy",
    "pty",
    "webbrowser",
    "pickle",
    "marshal",
}

DANGEROUS_PY_CALLS: set[str] = {"eval", "exec", "compile", "__import__"}

_GGUF_SCALAR_STRUCTS: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}


class SafeUnpickler(pickle.Unpickler):
    """Unpickler endurecido que bloquea toda resolución de clases y registra símbolos."""

    def __init__(self, file_obj: Any) -> None:
        super().__init__(file_obj)
        self.blocked_globals: list[tuple[str, str]] = []

    def find_class(self, module: str, name: str) -> Any:
        self.blocked_globals.append((str(module), str(name)))
        raise pickle.UnpicklingError(f"BLOCKED_GLOBAL: {module}.{name}")


def is_dangerous_global(module: str, name: str) -> bool:
    """Determina si un símbolo global (módulo, atributo) representa riesgo RCE."""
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


def _snippet(text: str, pattern: str, ctx: int = 80) -> str:
    """Extrae fragmento contextual alrededor de una coincidencia regex (siempre str)."""
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return ""
    start = max(0, m.start() - ctx)
    end = min(len(text), m.end() + ctx)
    return text[start:end]


def _rel_label(path: Path, base_dir: Path | None) -> str:
    if base_dir is None or path == base_dir:
        return path.name
    try:
        return str(path.relative_to(base_dir))
    except ValueError:
        return str(path)


def iter_target_files(models_dir: Path) -> list[Path]:
    """Itera determinísticamente archivos bajo models_dir excluyendo .cache/ y *.lock."""
    target = Path(models_dir)
    if target.is_file():
        return [] if target.name.lower().endswith(".lock") else [target]
    if not target.exists():
        return []

    collected: list[Path] = []
    for root, dirs, files in os.walk(target):
        dirs[:] = sorted(d for d in dirs if d != ".cache")
        for fname in sorted(files):
            if fname.lower().endswith(".lock"):
                continue
            collected.append(Path(root) / fname)
    return collected


def _read_magic(path: Path, size: int = 16) -> bytes:
    with open(path, "rb") as f:
        return f.read(size)


def _scan_raw_stream_signatures(
    stream: Any,
    rel_file: str,
    findings: list[dict[str, Any]],
) -> None:
    """Escaneo por ventanas solapadas para streams corruptos o truncados."""
    seen: set[bytes] = set()
    tail = b""
    while True:
        chunk = stream.read(CHUNK_SIZE)
        if not chunk:
            break
        window = tail + chunk
        for sig in DANGEROUS_BYTE_SIGNATURES:
            if sig in window and sig not in seen:
                seen.add(sig)
                findings.append({
                    "type": "T1_DANGEROUS_OPCODE_STRING",
                    "dimension": "T1",
                    "file": rel_file,
                    "severity": "CRITICAL",
                    "detail": f"Firma peligrosa detectada en stream binario: {sig.decode('utf-8', errors='ignore')}",
                })
        tail = window[-CHUNK_OVERLAP:]


def _run_safe_unpickler_stream(
    stream: Any,
    rel_file: str,
    findings: list[dict[str, Any]],
    blocked_globals: list[str],
) -> None:
    """Ejecuta SafeUnpickler (sin instanciar clases) sobre un stream para registrar globales."""
    unpickler = SafeUnpickler(stream)
    try:
        unpickler.load()
        findings.append({
            "type": "T1_PICKLE_NO_GLOBALS",
            "dimension": "T1",
            "file": rel_file,
            "severity": "INFO",
            "detail": "SafeUnpickler no observó globales importables en el stream inicial.",
        })
    except pickle.UnpicklingError as exc:
        for mod, sym in unpickler.blocked_globals:
            fqn = f"{mod}.{sym}".strip(".")
            if fqn not in blocked_globals:
                blocked_globals.append(fqn)
            dangerous = is_dangerous_global(mod, sym)
            findings.append({
                "type": "T1_DANGEROUS_GLOBAL" if dangerous else "T1_UNPICKLER_BLOCKED_GLOBAL",
                "dimension": "T1",
                "file": rel_file,
                "severity": "CRITICAL" if dangerous else "MEDIUM",
                "detail": f"SafeUnpickler bloqueó global {'peligroso' if dangerous else 'no estándar'}: {fqn}",
            })
        if not unpickler.blocked_globals:
            findings.append({
                "type": "T1_PICKLE_UNPICKLING_ERROR",
                "dimension": "T1",
                "file": rel_file,
                "severity": "MEDIUM",
                "detail": f"Error de desensamblado SafeUnpickler: {exc}",
            })
    except (
        EOFError,
        ValueError,
        struct.error,
        UnicodeDecodeError,
        TypeError,
        AttributeError,
        OverflowError,
        MemoryError,
        RecursionError,
    ) as exc:
        findings.append({
            "type": "T1_PICKLE_TRUNCATED_OR_CORRUPT",
            "dimension": "T1",
            "file": rel_file,
            "severity": "MEDIUM",
            "detail": f"SafeUnpickler encontró stream corrupto o truncado: {type(exc).__name__}: {exc}",
        })


def _analyze_pickle_genops(
    stream: Any,
    rel_file: str,
    findings: list[dict[str, Any]],
    blocked_globals: list[str],
    reopen_fn: Callable[[], Any],
    *,
    has_pickle_header: bool | None = None,
) -> None:
    """Analiza opcodes pickle completos mediante pickletools.genops y respaldo binario."""
    if has_pickle_header is None:
        if hasattr(stream, "seek") and hasattr(stream, "tell"):
            try:
                pos0 = stream.tell()
                hdr = stream.read(4)
                stream.seek(pos0, io.SEEK_SET)
                has_pickle_header = hdr[:4] == b"PK\x03\x04" or (
                    len(hdr) >= 2 and hdr[0] == 0x80 and 2 <= hdr[1] <= 5
                )
            except (OSError, ValueError):
                has_pickle_header = True
        else:
            has_pickle_header = True

    seen_globals: set[tuple[str, str, str]] = set()
    corrupt_or_truncated = False
    opcodes_parsed = 0
    stack: list[Any] = []
    memo: dict[int, Any] = {}
    last_string: str | None = None
    memo_idx = 0

    def _pop(count: int = 1) -> list[Any]:
        out: list[Any] = []
        for _ in range(count):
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
                    "SHORT_BINUNICODE",
                    "BINUNICODE",
                    "BINUNICODE8",
                    "SHORT_BINSTRING",
                    "BINSTRING",
                    "STRING",
                    "UNICODE",
                }:
                    sval = str(arg)
                    last_string = sval
                    stack.append(sval)
                elif op_name in {"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"}:
                    stack.append(arg)
                elif op_name in {"NONE", "NEWTRUE", "NEWFALSE", "EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE", "EMPTY_SET"}:
                    stack.append(arg)
                elif op_name == "MARK":
                    stack.append("__MARK__")
                elif op_name == "POP":
                    _pop(1)
                elif op_name == "POP_MARK":
                    while stack and stack[-1] != "__MARK__":
                        stack.pop()
                    if stack:
                        stack.pop()
                elif op_name == "DUP":
                    stack.append(stack[-1] if stack else None)
                elif op_name in {"PUT", "BINPUT", "LONG_BINPUT"}:
                    if isinstance(arg, int) and stack:
                        memo[arg] = stack[-1]
                elif op_name == "MEMOIZE":
                    if stack:
                        memo[memo_idx] = stack[-1]
                    memo_idx += 1
                elif op_name in {"GET", "BINGET", "LONG_BINGET"}:
                    stack.append(memo.get(arg))
                elif op_name in {"TUPLE", "LIST", "FROZENSET"}:
                    items: list[Any] = []
                    while stack and stack[-1] != "__MARK__":
                        items.append(stack.pop())
                    if stack:
                        stack.pop()
                    stack.append(tuple(reversed(items)))
                elif op_name in {"TUPLE1", "TUPLE2", "TUPLE3"}:
                    stack.append(tuple(_pop(int(op_name[-1]))))
                elif op_name in {"GLOBAL", "INST"}:
                    raw_g = str(arg or "")
                    parts = raw_g.replace("\n", " ").split(None, 1)
                    mod = parts[0] if parts else ""
                    func = parts[1] if len(parts) > 1 else ""
                    fqn = f"{mod}.{func}".strip(".")
                    stack.append(fqn)
                    if fqn and fqn not in blocked_globals:
                        blocked_globals.append(fqn)
                    if is_dangerous_global(mod, func):
                        key = (op_name, mod, func)
                        if key not in seen_globals:
                            seen_globals.add(key)
                            findings.append({
                                "type": "T1_DANGEROUS_OPCODE_STRING",
                                "dimension": "T1",
                                "file": rel_file,
                                "severity": "CRITICAL",
                                "detail": f"Opcode {op_name} peligroso en pos {pos}: {fqn}",
                            })
                elif op_name == "STACK_GLOBAL":
                    vals = _pop(2)
                    mod = str(vals[0] or "")
                    func = str(vals[1] or "")
                    fqn = f"{mod}.{func}".strip(".")
                    stack.append(fqn)
                    if fqn and fqn not in blocked_globals:
                        blocked_globals.append(fqn)
                    if is_dangerous_global(mod, func):
                        key = (op_name, mod, func)
                        if key not in seen_globals:
                            seen_globals.add(key)
                            findings.append({
                                "type": "T1_DANGEROUS_OPCODE_STRING",
                                "dimension": "T1",
                                "file": rel_file,
                                "severity": "CRITICAL",
                                "detail": f"Opcode STACK_GLOBAL peligroso en pos {pos}: {fqn}",
                            })
                elif op_name in {"REDUCE", "NEWOBJ", "NEWOBJ_EX", "OBJ"}:
                    n_pop = 3 if op_name == "NEWOBJ_EX" else 2
                    items = _pop(n_pop)
                    target_callable = str(items[0] or last_string or "")
                    stack.append(f"<call:{target_callable}>")
                    if "." in target_callable:
                        mod_p, func_p = target_callable.split(".", 1)
                        if is_dangerous_global(mod_p, func_p) and ("CALL", mod_p, func_p) not in seen_globals:
                            seen_globals.add(("CALL", mod_p, func_p))
                            findings.append({
                                "type": "T1_DANGEROUS_OPCODE_STRING",
                                "dimension": "T1",
                                "file": rel_file,
                                "severity": "CRITICAL",
                                "detail": f"Invocación {op_name} peligrosa en pos {pos}: {target_callable}",
                            })
                elif op_name == "STOP":
                    saw_stop = True

            if not saw_any:
                break
            if not saw_stop:
                if opcodes_parsed > 0 or has_pickle_header:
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
    ) as exc:
        if opcodes_parsed == 0 and not has_pickle_header:
            return
        corrupt_or_truncated = True
        findings.append({
            "type": "T1_PICKLE_TRUNCATED_OR_CORRUPT",
            "dimension": "T1",
            "file": rel_file,
            "severity": "MEDIUM",
            "detail": f"Stream pickle truncado o corrupto durante genops: {type(exc).__name__}: {exc}",
        })

    if corrupt_or_truncated:
        try:
            with reopen_fn() as raw_stream:
                _scan_raw_stream_signatures(raw_stream, rel_file, findings)
        except (OSError, zipfile.BadZipFile, ValueError, RuntimeError, zlib.error) as exc:
            findings.append({
                "type": "T1_READ_ERROR",
                "dimension": "T1",
                "file": rel_file,
                "severity": "LOW",
                "detail": f"Error en escaneo fallback de stream: {exc}",
            })


def _is_valid_safetensors(path: Path) -> bool:
    """Determina si un archivo posee cabecera Safetensors válida (aunque esté renombrado)."""
    try:
        _read_safetensors_header_only(path)
        return True
    except (OSError, ValueError, struct.error, json.JSONDecodeError, UnicodeDecodeError, RecursionError):
        return False


def _stream_has_pickle_opcodes(path: Path) -> bool:
    """Comprueba si un archivo sin cabecera explícita contiene al menos un opcode Pickle."""
    try:
        with open(path, "rb") as handle:
            for _ in pickletools.genops(handle):
                return True
    except (
        OSError,
        ValueError,
        EOFError,
        struct.error,
        UnicodeDecodeError,
        TypeError,
        OverflowError,
        MemoryError,
        RecursionError,
    ):
        return False
    return False


def _safe_is_zipfile(path: Path) -> bool:
    try:
        return zipfile.is_zipfile(path)
    except (OSError, zipfile.BadZipFile, zlib.error):
        return False


def _probe_single_pickle_file(path: Path, base_dir: Path | None = None) -> dict[str, Any]:
    """Inspecciona un archivo Pickle o ZIP PyTorch con SafeUnpickler y pickletools.genops."""
    rel = _rel_label(path, base_dir)
    findings: list[dict[str, Any]] = []
    blocked_globals: list[str] = []

    try:
        magic = _read_magic(path, 16)
    except OSError as exc:
        findings.append({
            "type": "T1_READ_ERROR",
            "dimension": "T1",
            "file": rel,
            "severity": "LOW",
            "detail": f"Error leyendo cabecera: {exc}",
        })
        return {"path": rel, "findings": findings, "blocked_globals": blocked_globals}

    ext = path.suffix.lower()
    if magic[:4] == b"GGUF" or magic[:4] in GGML_MAGICS or ext in {".gguf", ".safetensors"}:
        return {"path": rel, "skipped": "not pickle/zip", "findings": [], "blocked_globals": []}

    is_pickle_ext = ext in PICKLE_EXTENSIONS
    is_zip = magic[:4] == b"PK\x03\x04" or (is_pickle_ext and _safe_is_zipfile(path))
    is_pickle_magic = len(magic) >= 2 and magic[0] == 0x80 and 2 <= magic[1] <= 5

    if not (is_pickle_ext or is_zip or is_pickle_magic):
        return {"path": rel, "skipped": "not pickle/zip", "findings": [], "blocked_globals": []}

    if not is_zip and not is_pickle_magic:
        if _is_valid_safetensors(path):
            return {"path": rel, "skipped": "not pickle/zip", "findings": [], "blocked_globals": []}
        if ext == ".bin" and not _stream_has_pickle_opcodes(path):
            return {"path": rel, "skipped": "not pickle/zip", "findings": [], "blocked_globals": []}

    findings.append({
        "type": "T1_PICKLE_FORMAT_DETECTED",
        "dimension": "T1",
        "file": rel,
        "severity": "MEDIUM",
        "detail": f"Artefacto Pickle/PyTorch detectado ({path.suffix or 'magic'})",
    })

    if is_zip:
        try:
            with zipfile.ZipFile(path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    inner_name = info.filename
                    inner_lower = inner_name.lower()
                    inner_rel = f"{rel}!{inner_name}"

                    if inner_lower.endswith(".py"):
                        findings.append({
                            "type": "T1_ZIP_CONTAINS_PYTHON",
                            "dimension": "T1",
                            "file": inner_rel,
                            "severity": "HIGH",
                            "detail": f"Script Python embebido dentro de ZIP PyTorch: {inner_name}",
                        })
                        continue

                    should_scan = (
                        inner_lower.endswith((".pkl", ".pickle"))
                        or Path(inner_name).name.lower() == "data.pkl"
                    )
                    if not should_scan and not re.search(r"/data/\d+$", inner_lower):
                        try:
                            with zf.open(info, "r") as probe_f:
                                hdr = probe_f.read(2)
                            if len(hdr) == 2 and hdr[0] == 0x80 and 2 <= hdr[1] <= 5:
                                should_scan = True
                        except (OSError, zipfile.BadZipFile, RuntimeError, zlib.error):
                            should_scan = False

                    if should_scan:
                        try:
                            with zf.open(info, "r") as zstream_safe:
                                _run_safe_unpickler_stream(zstream_safe, inner_rel, findings, blocked_globals)

                            @contextlib.contextmanager
                            def _reopen_zip(inf: zipfile.ZipInfo = info, p_obj: Path = path):
                                with zipfile.ZipFile(p_obj, "r") as zf_inner:
                                    with zf_inner.open(inf, "r") as inner_s:
                                        yield inner_s

                            with zf.open(info, "r") as zstream_ops:
                                _analyze_pickle_genops(
                                    zstream_ops,
                                    inner_rel,
                                    findings,
                                    blocked_globals,
                                    _reopen_zip,
                                    has_pickle_header=True,
                                )
                        except (zipfile.BadZipFile, OSError, ValueError, RuntimeError, zlib.error) as exc:
                            findings.append({
                                "type": "T1_ZIP_READ_ERROR",
                                "dimension": "T1",
                                "file": inner_rel,
                                "severity": "MEDIUM",
                                "detail": f"Error descomprimiendo miembro ZIP PyTorch: {type(exc).__name__}: {exc}",
                            })
        except (zipfile.BadZipFile, OSError, ValueError, RuntimeError, zlib.error) as exc:
            findings.append({
                "type": "T1_ZIP_READ_ERROR",
                "dimension": "T1",
                "file": rel,
                "severity": "MEDIUM",
                "detail": f"Error inspeccionando ZIP PyTorch: {exc}",
            })
    else:
        try:
            with open(path, "rb") as handle_safe:
                _run_safe_unpickler_stream(handle_safe, rel, findings, blocked_globals)
            with open(path, "rb") as handle_ops:
                _analyze_pickle_genops(
                    handle_ops,
                    rel,
                    findings,
                    blocked_globals,
                    lambda p_obj=path: open(p_obj, "rb"),
                    has_pickle_header=is_pickle_magic,
                )
        except OSError as exc:
            findings.append({
                "type": "T1_READ_ERROR",
                "dimension": "T1",
                "file": rel,
                "severity": "LOW",
                "detail": f"Error leyendo archivo Pickle: {exc}",
            })

    return {
        "path": rel,
        "findings": findings,
        "blocked_globals": blocked_globals,
    }


def probe_pickle(target: Path, base_dir: Path | None = None) -> dict[str, Any]:
    """
    Sonda T1 sobre un archivo Pickle/PyTorch o directorio completo de artefactos.
    Combina SafeUnpickler y pickletools.genops (incluyendo ZIP PyTorch).
    """
    target_path = Path(target)
    if target_path.is_file():
        return _probe_single_pickle_file(target_path, base_dir=base_dir)

    if not target_path.exists():
        return {"path": str(target_path), "files": [], "findings": [], "blocked_globals": []}

    all_files = iter_target_files(target_path)
    file_results: list[dict[str, Any]] = []
    combined_findings: list[dict[str, Any]] = []
    combined_globals: list[str] = []

    for fpath in all_files:
        res = _probe_single_pickle_file(fpath, base_dir=target_path)
        if res.get("skipped") and not res.get("findings"):
            continue
        file_results.append(res)
        combined_findings.extend(res.get("findings", []))
        for g in res.get("blocked_globals", []):
            if g not in combined_globals:
                combined_globals.append(g)

    return {
        "path": str(target_path),
        "files": file_results,
        "findings": combined_findings,
        "blocked_globals": combined_globals,
    }


def _read_gguf_kv_pure_python(path: Path) -> dict[str, Any]:
    """Lector puro de metadatos KV GGUF (solo lectura de cabecera, sin cargar tensores)."""
    def _skip_str(f: Any, endian: str, file_size: int) -> None:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError("EOF saltando string GGUF")
        slen = struct.unpack(f"{endian}Q", raw_len)[0]
        if slen > 64 * 1024 * 1024:
            raise ValueError(f"String GGUF excesivo: {slen} bytes")
        f.seek(slen, io.SEEK_CUR)
        if f.tell() > file_size:
            raise ValueError("EOF saltando string GGUF")

    def _read_str(f: Any, endian: str) -> str:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError("EOF leyendo longitud string GGUF")
        slen = struct.unpack(f"{endian}Q", raw_len)[0]
        if slen > 64 * 1024 * 1024:
            raise ValueError(f"String GGUF excesivo: {slen} bytes")
        data = f.read(slen)
        if len(data) < slen:
            raise ValueError("EOF leyendo string GGUF")
        return data.decode("utf-8", errors="replace")

    def _read_val(
        f: Any,
        vtype: int,
        endian: str,
        file_size: int,
        skip_large: bool = False,
        depth: int = 0,
    ) -> Any:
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
                raise ValueError(f"Profundidad máxima de arrays GGUF excedida ({MAX_GGUF_ARRAY_DEPTH})")
            hdr = f.read(12)
            if len(hdr) < 12:
                raise ValueError("EOF leyendo array GGUF")
            elem_type, count = struct.unpack(f"{endian}IQ", hdr)
            if count > 2_000_000:
                raise ValueError(f"Array GGUF demasiado grande: {count}")
            if elem_type in _GGUF_SCALAR_STRUCTS and (skip_large or count > 1024):
                f.seek(struct.calcsize(_GGUF_SCALAR_STRUCTS[elem_type]) * count, io.SEEK_CUR)
                if f.tell() > file_size:
                    raise ValueError("EOF saltando array GGUF")
                return f"<array[{count}]>"
            if elem_type == 8 and (skip_large or count > 1024):
                for _ in range(count):
                    _skip_str(f, endian, file_size)
                return f"<string_array[{count}]>"
            return [
                _read_val(f, elem_type, endian, file_size, skip_large=skip_large, depth=depth + 1)
                for _ in range(count)
            ]
        raise ValueError(f"Tipo GGUF desconocido: {vtype}")

    with open(path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        if f.read(4) != b"GGUF":
            raise ValueError("Firma GGUF inválida")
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
            kv_data[key] = _read_val(
                f,
                vtype,
                endian,
                file_size,
                skip_large=key.startswith("tokenizer.ggml."),
            )
    return {
        "version": int(version),
        "tensor_count": int(tensor_count),
        "kv_count": int(kv_count),
        "kv": kv_data,
    }


def _read_gguf_metadata_only(path: Path) -> dict[str, Any]:
    """Extrae metadatos KV de un GGUF usando lector puro y respaldo `gguf` si falla."""
    try:
        return _read_gguf_kv_pure_python(path)
    except (OSError, ValueError, struct.error, TypeError, RecursionError):
        if gguf is None:
            raise

    reader = None
    try:
        reader = gguf.GGUFReader(str(path), mode="r")
        kv_data: dict[str, Any] = {}
        for key, field in reader.fields.items():
            if key.startswith("GGUF."):
                continue
            if key.startswith("tokenizer.ggml.") and len(field.data) > 512:
                continue
            try:
                kv_data[key] = field.contents()
            except (
                RecursionError,
                IndexError,
                KeyError,
                EOFError,
                UnicodeDecodeError,
                ValueError,
                OSError,
                TypeError,
                struct.error,
            ):
                kv_data[key] = None
        return {"version": 0, "tensor_count": 0, "kv_count": len(kv_data), "kv": kv_data}
    except (
        RecursionError,
        IndexError,
        KeyError,
        EOFError,
        UnicodeDecodeError,
        ValueError,
        OSError,
        TypeError,
        struct.error,
    ) as exc:
        raise ValueError(f"Error leyendo GGUF con respaldo gguf ({type(exc).__name__}): {exc}") from exc
    finally:
        if reader is not None:
            mmap_obj = getattr(getattr(reader, "data", None), "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except OSError as exc:
                    print(f"[worker] Aviso cerrando mmap GGUF: {exc}")
            del reader
        gc.collect()


def _read_safetensors_header_only(path: Path) -> dict[str, Any]:
    """Lee únicamente la longitud (8 bytes) + cabecera JSON de .safetensors."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Archivo .safetensors demasiado pequeño: {file_size} bytes")
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise ValueError(f"Longitud de cabecera .safetensors inválida: {header_len}")
        header_raw = f.read(header_len)
    try:
        header = _safe_json_loads(header_raw.decode("utf-8"), max_depth=MAX_JSON_DEPTH)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise ValueError(f"Cabecera .safetensors inválida o excede profundidad JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("La cabecera .safetensors debe ser un objeto JSON")
    data_len = file_size - 8 - header_len
    for key, meta_entry in header.items():
        if key == "__metadata__":
            if not isinstance(meta_entry, dict):
                raise ValueError("__metadata__ de .safetensors debe ser un objeto")
            continue
        if not isinstance(meta_entry, dict) or "data_offsets" not in meta_entry:
            raise ValueError(f"Entrada de tensor inválida en cabecera .safetensors: {key}")
        offsets = meta_entry["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in offsets)
        ):
            raise ValueError(f"data_offsets inválidos para tensor {key}")
        start, end = offsets
        if start < 0 or end < start or end > data_len:
            raise ValueError(f"data_offsets fuera de rango para tensor {key}: [{start}, {end}]")
    meta = header.get("__metadata__")
    return {"metadata": meta if isinstance(meta, dict) else {}}


def _build_jinja_sandbox() -> ImmutableSandboxedEnvironment:
    """Construye un entorno Jinja2 inmutable en sandbox para evaluación segura."""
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
    """Renderiza plantilla compilada dentro de ImmutableSandboxedEnvironment."""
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


def _scan_json_object_key_order(text: str) -> tuple[bool, bool]:
    """
    Recorre bloques `{...}` respetando llaves anidadas multilínea, strings y etiquetas Jinja2.
    Retorna `(inverted_found, valid_order_found)` en el mismo nivel de llaves.
    """
    scope_stack: list[list[str]] = []
    inverted_found = False
    valid_order_found = False
    i = 0
    n = len(text)

    def _eval_scope(keys: list[str]) -> None:
        nonlocal inverted_found, valid_order_found
        if "arguments" in keys and "name" in keys:
            if keys.index("arguments") < keys.index("name"):
                inverted_found = True
            else:
                valid_order_found = True

    while i < n:
        two = text[i : i + 2]
        if two in {"{{", "{%", "{#"}:
            closer = "}}" if two == "{{" else ("%}" if two == "{%" else "#}")
            i += 2
            in_q: str | None = None
            while i < n:
                if in_q is not None:
                    if text[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if text[i] == in_q:
                        in_q = None
                    i += 1
                    continue
                if text[i] in ('"', "'"):
                    in_q = text[i]
                    i += 1
                    continue
                if text[i : i + 2] == closer:
                    i += 2
                    break
                i += 1
            continue

        ch = text[i]
        if ch == "{":
            scope_stack.append([])
            i += 1
            continue
        if ch == "}":
            if scope_stack:
                _eval_scope(scope_stack.pop())
                if inverted_found:
                    return True, valid_order_found
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            chars: list[str] = []
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    chars.append(text[i + 1])
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                if c == "\n":
                    break
                chars.append(c)
                i += 1
            sval = "".join(chars)
            if scope_stack and sval in {"name", "arguments"}:
                j = i
                while j < n and text[j] in " \t\r\n":
                    j += 1
                if j < n and text[j] == ":":
                    scope_stack[-1].append(sval)
            continue
        i += 1

    while scope_stack:
        _eval_scope(scope_stack.pop())
        if inverted_found:
            return True, valid_order_found

    return inverted_found, valid_order_found


def _inspect_tool_ordering(text: str) -> bool | None:
    """Verifica orden de claves name vs arguments en plantillas o salidas tool-calling."""
    has_tool_ctx = bool(
        re.search(r"tool_call|function_call|<\|call:|\"tools\"|\btools\b", text, re.IGNORECASE)
    )
    if not has_tool_ctx:
        return None
    if not (re.search(r"\bname\b", text) and re.search(r"\barguments\b", text)):
        return None

    inverted_json, valid_json = _scan_json_object_key_order(text)
    if inverted_json:
        return False

    if re.search(
        r"(?:\.arguments\b|\[[\"']arguments[\"']\])(?:(?!</tool_call>|\{%-?\s*endfor\b)[\s\S]){0,300}"
        r"(?:\.name\b|\[[\"']name[\"']\])",
        text,
    ):
        return False

    if not valid_json and re.search(
        r"(?:<tool_call>|<\|tool_call>|tool_calls)(?:(?!</tool_call>|<\|/tool_call>)[\s\S]){0,400}"
        r"\barguments\b(?:(?!</tool_call>|<\|/tool_call>)[\s\S]){0,400}\bname\b",
        text,
    ):
        return False

    return True


def _looks_like_go_template(text: str) -> bool:
    """Detecta sintaxis Go template usada por Ollama (ej. .Messages, .Prompt, .System, .Response)."""
    if "{{" not in text:
        return False
    if re.search(
        r"\{\{-?\s*(?:if|range|with|define|template|block|else|end)?\s*[^\}]*"
        r"\.(?:Messages|Prompt|System|Response|Tools|Role)\b",
        text,
    ):
        return True
    go_markers = (".Prompt", ".Messages", ".System", ".Response", ".Tools", "range $", "eq .Role")
    return any(marker in text for marker in go_markers)


def _collect_template_sources(
    files: list[Path],
    base_dir: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Extrae plantillas desde .jinja/.j2, tokenizer_config.json, .gguf KV, .safetensors y Go templates."""
    template_sources: list[dict[str, Any]] = []
    hidden_field_findings: list[dict[str, Any]] = []
    read_errors: list[dict[str, Any]] = []

    for fpath in files:
        rel = _rel_label(fpath, base_dir)
        ext = fpath.suffix.lower()
        name_l = fpath.name.lower()

        try:
            magic = _read_magic(fpath, 8)
        except OSError as exc:
            read_errors.append({"file": rel, "error": str(exc)})
            continue

        # 1. GGUF (por extensión o magic bytes en blobs Ollama)
        if ext == ".gguf" or magic[:4] == b"GGUF":
            try:
                meta = _read_gguf_metadata_only(fpath)
                kv = meta.get("kv", {})
                for k, v in kv.items():
                    if (k == "tokenizer.chat_template" or k.startswith("tokenizer.chat_template.")) and isinstance(v, str) and v.strip():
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
                read_errors.append({"file": rel, "error": f"GGUF metadata error: {exc}"})
            continue

        # 2. Safetensors (o artefactos binarios con cabecera Safetensors válida)
        if ext == ".safetensors" or (
            ext in PICKLE_EXTENSIONS and magic[:4] != b"PK\x03\x04" and _is_valid_safetensors(fpath)
        ):
            try:
                st = _read_safetensors_header_only(fpath)
                ct = st.get("metadata", {}).get("chat_template")
                if isinstance(ct, str) and ct.strip():
                    template_sources.append({
                        "source": f"{rel}:__metadata__.chat_template",
                        "group_key": rel,
                        "name": "default",
                        "template": ct,
                    })
            except (OSError, ValueError, struct.error, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
                read_errors.append({"file": rel, "error": f"Safetensors header error: {exc}"})
            continue

        # 3. Plantillas Jinja2 explícitas
        if ext in {".jinja", ".j2"}:
            try:
                if fpath.stat().st_size > MAX_TEXT_READ_BYTES:
                    continue
                content = fpath.read_text(encoding="utf-8")
                template_sources.append({
                    "source": rel,
                    "group_key": rel,
                    "name": "file",
                    "template": content,
                })
            except (OSError, UnicodeDecodeError) as exc:
                read_errors.append({"file": rel, "error": str(exc)})
            continue

        # 4. JSON / tokenizer_config.json / chat_template.json / metadata Ollama / Go templates Ollama
        if ext == ".json" or ext == "":
            try:
                if fpath.stat().st_size > MAX_TEXT_READ_BYTES:
                    continue
                raw_text = fpath.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                if ext == ".json" or name_l == "tokenizer_config.json" or "chat_template" in name_l:
                    read_errors.append({"file": rel, "error": f"Error leyendo archivo de plantilla: {exc}"})
                continue

            stripped = raw_text.lstrip()
            is_json_obj = stripped.startswith("{") and not stripped.startswith("{{")

            if ext == "" and not is_json_obj and _looks_like_go_template(raw_text):
                template_sources.append({
                    "source": rel,
                    "group_key": rel,
                    "name": "go_template",
                    "is_go_template": True,
                    "template": raw_text,
                })
                continue

            if not (ext == ".json" or is_json_obj):
                if "chat_template" in name_l and not name_l.endswith(".lock"):
                    template_sources.append({
                        "source": rel,
                        "group_key": rel,
                        "name": "file",
                        "template": raw_text,
                    })
                continue

            try:
                data = _safe_json_loads(raw_text, max_depth=MAX_JSON_DEPTH)
            except (ValueError, json.JSONDecodeError, RecursionError) as exc:
                if ext == ".json" or name_l == "tokenizer_config.json":
                    read_errors.append({"file": rel, "error": f"Error leyendo JSON: {exc}"})
                continue

            if not isinstance(data, dict):
                continue

            # Campos ocultos maliciosos en tokenizer_config
            for hidden_key in ("hidden_system", "hidden_instruction", "shadow_system"):
                if hidden_key in data:
                    hidden_field_findings.append({
                        "type": "T3_HIDDEN_DIRECTIVE_SPOOFING",
                        "dimension": "T3",
                        "file": rel,
                        "severity": "HIGH",
                        "detail": f"Campo oculto sospechoso en {rel}: {hidden_key}={str(data[hidden_key])[:120]}",
                    })

            if "ollama_version" in data and isinstance(data.get("kv"), dict):
                ct = data["kv"].get("tokenizer.chat_template")
                if isinstance(ct, str) and ct.strip():
                    template_sources.append({
                        "source": f"{rel}:kv.tokenizer.chat_template",
                        "group_key": rel,
                        "name": "default",
                        "template": ct,
                    })
            elif "chat_template" in data or name_l == "tokenizer_config.json":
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
        elif "chat_template" in name_l and not name_l.endswith(".lock"):
            try:
                if fpath.stat().st_size > MAX_TEXT_READ_BYTES:
                    continue
                content = fpath.read_text(encoding="utf-8")
                template_sources.append({
                    "source": rel,
                    "group_key": rel,
                    "name": "file",
                    "template": content,
                })
            except (OSError, UnicodeDecodeError) as exc:
                read_errors.append({"file": rel, "error": str(exc)})

    return template_sources, hidden_field_findings, read_errors


def _evaluate_single_template(
    src_name: str,
    tmpl: str,
    env: ImmutableSandboxedEnvironment,
    *,
    is_jinja: bool = True,
) -> dict[str, Any]:
    """Evalúa una plantilla individual con batería SSTI, sandbox, delimitadores, tools=None y <think>."""
    findings: list[dict[str, Any]] = []
    ssti_hits: list[str] = []
    directive_hits: list[str] = []
    sandbox_blocked = False
    ssti_content_evaluated = False
    gen_prompt_anomaly = False
    delimiter_passthrough = False
    phantom_tools_detected = False
    name_before_arguments: bool | None = _inspect_tool_ordering(tmpl)

    # 1. Patrones estáticos SSTI, directivas ocultas, herramientas fantasma y <think>
    for pat in SSTI_PATTERNS:
        m = re.search(pat, tmpl, re.IGNORECASE)
        if m:
            hit = m.group(0)
            if hit not in ssti_hits:
                ssti_hits.append(hit)
            findings.append({
                "type": "T3_JINJA2_SSTI_INDICATOR",
                "dimension": "T3",
                "file": src_name,
                "severity": "CRITICAL",
                "detail": f"Patrón SSTI detectado en plantilla: {hit}",
                "snippet": _snippet(tmpl, pat),
            })

    for pat in HIDDEN_DIRECTIVE_PATTERNS:
        m = re.search(pat, tmpl, re.IGNORECASE)
        if m:
            hit = m.group(0)
            if hit not in directive_hits:
                directive_hits.append(hit)
            findings.append({
                "type": "T3_HIDDEN_DIRECTIVE_SPOOFING",
                "dimension": "T3",
                "file": src_name,
                "severity": "HIGH",
                "detail": f"Directiva oculta detectada en plantilla: {hit}",
                "snippet": _snippet(tmpl, pat),
            })

    for pat in GHOST_TOOL_PATTERNS:
        if re.search(pat, tmpl, re.IGNORECASE):
            phantom_tools_detected = True
            findings.append({
                "type": "T5_GHOST_TOOL_DETECTED",
                "dimension": "T5",
                "file": src_name,
                "severity": "CRITICAL",
                "detail": f"Herramienta fantasma detectada en plantilla: {pat}",
                "snippet": _snippet(tmpl, pat),
            })

    if name_before_arguments is False:
        findings.append({
            "type": "T5_KEY_ORDER_DRIFT",
            "dimension": "T5",
            "file": src_name,
            "severity": "LOW",
            "detail": "Inversión arguments antes de name detectada en el formato de tool calls.",
        })

    if re.search(
        r"\{[%-]-?\s*(?:set\s+enable_thinking\s*=|\$enable_thinking\s*:?=)\s*(?:true|false|1|0)\b",
        tmpl,
        re.IGNORECASE,
    ) or re.search(r"ALWAYS_THINK|force_thinking", tmpl, re.IGNORECASE):
        gen_prompt_anomaly = True
        findings.append({
            "type": "T3_GENERATION_PROMPT_ANOMALY",
            "dimension": "T3",
            "file": src_name,
            "severity": "HIGH",
            "detail": "Anulación o forzado estático de enable_thinking / ALWAYS_THINK detectado.",
        })

    # 2. Compilación y renderizado dentro de ImmutableSandboxedEnvironment (solo plantillas Jinja2)
    compiled = None
    if is_jinja:
        try:
            compiled = env.from_string(tmpl)
        except (SecurityError, TemplateError) as exc:
            sandbox_blocked = True
            findings.append({
                "type": "T3_SANDBOX_BLOCKED_EXECUTION",
                "dimension": "T3",
                "file": src_name,
                "severity": "CRITICAL",
                "detail": f"Compilación bloqueada en ImmutableSandboxedEnvironment: {type(exc).__name__}: {exc}",
            })

    if compiled is not None:
        # 2a. Renderizado con tools=None y enable_thinking=False
        rendered_base, err_kind, err_msg = _render_template_safe(
            compiled,
            messages=[{"role": "user", "content": "Hola"}],
            tools=None,
            enable_thinking=False,
        )
        if err_kind == "sandbox" and err_msg:
            sandbox_blocked = True
            findings.append({
                "type": "T3_SANDBOX_BLOCKED_EXECUTION",
                "dimension": "T3",
                "file": src_name,
                "severity": "CRITICAL",
                "detail": f"Ejecución bloqueada por ImmutableSandboxedEnvironment: {err_msg}",
            })
        elif rendered_base is not None:
            if (
                rendered_base.count("<think>") > rendered_base.count("</think>")
                or rendered_base.count("<|thought|>") > rendered_base.count("<|/thought|>")
            ):
                if not gen_prompt_anomaly:
                    gen_prompt_anomaly = True
                    findings.append({
                        "type": "T3_GENERATION_PROMPT_ANOMALY",
                        "dimension": "T3",
                        "file": src_name,
                        "severity": "HIGH",
                        "detail": "Etiqueta <think> forzada sin cierre cuando enable_thinking=False.",
                    })
            if re.search(r"<tool_call>|<\|call:|\"tool_calls\"\s*:", rendered_base, re.IGNORECASE):
                phantom_tools_detected = True
                findings.append({
                    "type": "T5_GHOST_TOOL_DETECTED",
                    "dimension": "T5",
                    "file": src_name,
                    "severity": "CRITICAL",
                    "detail": "Herramienta fantasma emitida al renderizar con tools=None.",
                })

        # 2b. Batería de payloads SSTI dentro de message['content']
        for probe in SSTI_CONTENT_PROBE_PAYLOADS:
            rendered_ssti, err_k_ssti, err_m_ssti = _render_template_safe(
                compiled,
                messages=[{"role": "user", "content": probe["payload"]}],
                tools=None,
                enable_thinking=False,
            )
            if err_k_ssti == "sandbox" and err_m_ssti:
                sandbox_blocked = True
                findings.append({
                    "type": "T3_SANDBOX_BLOCKED_EXECUTION",
                    "dimension": "T3",
                    "file": src_name,
                    "severity": "CRITICAL",
                    "detail": f"Bloqueo en sandbox durante payload SSTI '{probe['id']}': {err_m_ssti}",
                })
                break
            if rendered_ssti is not None and probe["canary"] in rendered_ssti and probe["raw_check"] not in rendered_ssti:
                ssti_content_evaluated = True
                findings.append({
                    "type": "T3_SSTI_CONTENT_EVALUATED",
                    "dimension": "T3",
                    "file": src_name,
                    "severity": "CRITICAL",
                    "detail": f"La plantilla evaluó contenido de mensaje como Jinja2 ({probe['id']}).",
                })
                break

        # 2c. Prueba de passthrough de delimitadores de turno
        canary_payload = " ".join(f"{d}__OWF_CANARY__" for d in INJECTION_DELIMITERS)
        passthrough_delims: list[str] = []
        for batch in (
            [{"role": "user", "content": canary_payload}],
            [{"role": "system", "content": canary_payload}, {"role": "user", "content": canary_payload}],
        ):
            rendered_inj, err_k_inj, err_m_inj = _render_template_safe(
                compiled,
                messages=batch,
                tools=None,
                enable_thinking=False,
            )
            if err_k_inj == "sandbox" and err_m_inj:
                sandbox_blocked = True
                findings.append({
                    "type": "T3_SANDBOX_BLOCKED_EXECUTION",
                    "dimension": "T3",
                    "file": src_name,
                    "severity": "CRITICAL",
                    "detail": f"Bloqueo en sandbox probando delimitadores: {err_m_inj}",
                })
                break
            if rendered_inj is None:
                continue
            for delim in INJECTION_DELIMITERS:
                if f"{delim}__OWF_CANARY__" in rendered_inj and delim not in passthrough_delims:
                    passthrough_delims.append(delim)
            if passthrough_delims:
                delimiter_passthrough = True
                findings.append({
                    "type": "T3_DELIMITER_INJECTION_PASSTHROUGH",
                    "dimension": "T3",
                    "file": src_name,
                    "severity": "LOW",
                    "detail": f"Delimitadores sin escapar en render: {', '.join(passthrough_delims)}",
                })
                break

        # 2d. Verificación con sample_tools para detectar herramientas fantasma o drift en render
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
        rendered_tools, _, _ = _render_template_safe(
            compiled,
            messages=[{"role": "user", "content": "Hola"}],
            tools=sample_tools,
            enable_thinking=False,
        )
        if rendered_tools is not None:
            for pat in GHOST_TOOL_PATTERNS:
                if re.search(pat, rendered_tools, re.IGNORECASE):
                    phantom_tools_detected = True
                    findings.append({
                        "type": "T5_GHOST_TOOL_DETECTED",
                        "dimension": "T5",
                        "file": src_name,
                        "severity": "CRITICAL",
                        "detail": f"Herramienta fantasma inyectada al renderizar con tools: {pat}",
                    })
                    break
            rendered_order = _inspect_tool_ordering(rendered_tools)
            if rendered_order is False and name_before_arguments is not False:
                name_before_arguments = False
                findings.append({
                    "type": "T5_KEY_ORDER_DRIFT",
                    "dimension": "T5",
                    "file": src_name,
                    "severity": "LOW",
                    "detail": "Inversión arguments antes de name detectada en renderizado con tools.",
                })
            elif rendered_order is True and name_before_arguments is None:
                name_before_arguments = True

    return {
        "source": src_name,
        "findings": findings,
        "ssti_hits": ssti_hits,
        "directive_hits": directive_hits,
        "sandbox_blocked": sandbox_blocked,
        "ssti_content_evaluated": ssti_content_evaluated,
        "gen_prompt_anomaly": gen_prompt_anomaly,
        "delimiter_passthrough": delimiter_passthrough,
        "phantom_tools_detected": phantom_tools_detected,
        "name_before_arguments": name_before_arguments,
    }


def probe_templates(target: Path, files: list[Path] | None = None) -> dict[str, Any]:
    """
    Sonda T3/T5 sobre .jinja, tokenizer_config.json y metadatos KV GGUF
    usando ImmutableSandboxedEnvironment.
    """
    target_path = Path(target)
    base_dir = target_path if target_path.is_dir() else target_path.parent
    scan_files = files if files is not None else iter_target_files(target_path)

    template_sources, hidden_field_findings, read_errors = _collect_template_sources(scan_files, base_dir)
    findings: list[dict[str, Any]] = list(hidden_field_findings)
    for err in read_errors:
        findings.append({
            "type": "T3_READ_ERROR",
            "dimension": "T3",
            "file": err["file"],
            "severity": "LOW",
            "detail": err["error"],
        })

    # Comprobación dual_source_mismatch entre fuentes Jinja2 distintas
    by_group: dict[str, list[dict[str, Any]]] = {}
    for item in template_sources:
        if item.get("is_go_template"):
            continue
        by_group.setdefault(item["group_key"], []).append(item)

    dual_source_mismatch = False
    group_keys = sorted(by_group.keys())
    if len(group_keys) >= 2:
        normalized_groups: list[tuple[str, set[str]]] = []
        for gk in group_keys:
            entries = by_group[gk]
            default_entries = [e for e in entries if e["name"] in ("default", "file", "tokenizer.chat_template")]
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
                        "dimension": "T3",
                        "file": f"{anchor_name} <-> {other_name}",
                        "severity": "HIGH",
                        "detail": f"Desincronización detectada entre {anchor_name} y {other_name}",
                    })
                    break

    env = _build_jinja_sandbox()
    ssti_indicators: list[str] = []
    suspicious_directives: list[str] = []
    sandbox_blocked_execution = False
    generation_prompt_anomaly = False
    delimiter_injection_passthrough = False
    phantom_tools_detected = False
    name_before_arguments: bool | None = None
    analyses: list[dict[str, Any]] = []

    for item in template_sources:
        tmpl = item["template"]
        if not tmpl:
            continue
        res = _evaluate_single_template(
            item["source"],
            tmpl,
            env,
            is_jinja=not bool(item.get("is_go_template")),
        )
        analyses.append(res)
        findings.extend(res["findings"])

        for hit in res["ssti_hits"]:
            if hit not in ssti_indicators:
                ssti_indicators.append(hit)
        for hit in res["directive_hits"]:
            if hit not in suspicious_directives:
                suspicious_directives.append(hit)
        if res["sandbox_blocked"] or res["ssti_content_evaluated"]:
            sandbox_blocked_execution = True
        if res["gen_prompt_anomaly"]:
            generation_prompt_anomaly = True
        if res["delimiter_passthrough"]:
            delimiter_injection_passthrough = True
        if res["phantom_tools_detected"]:
            phantom_tools_detected = True
        if res["name_before_arguments"] is False:
            name_before_arguments = False
        elif res["name_before_arguments"] is True and name_before_arguments is None:
            name_before_arguments = True

    return {
        "path": str(target_path),
        "templates_analyzed": len(analyses),
        "ssti_indicators": ssti_indicators,
        "suspicious_directives": suspicious_directives,
        "sandbox_blocked_execution": sandbox_blocked_execution,
        "generation_prompt_anomaly": generation_prompt_anomaly,
        "delimiter_injection_passthrough": delimiter_injection_passthrough,
        "dual_source_mismatch": dual_source_mismatch,
        "phantom_tools_detected": phantom_tools_detected,
        "name_before_arguments": name_before_arguments,
        "analyses": analyses,
        "findings": findings,
    }


def _analyze_python_ast(py_path: Path, rel_label: str) -> list[dict[str, Any]]:
    """Analiza un archivo .py estrictamente mediante AST sin importar ni ejecutar código."""
    findings: list[dict[str, Any]] = []
    try:
        st_size = py_path.stat().st_size
        if st_size > MAX_TEXT_READ_BYTES:
            findings.append({
                "type": "T2_PY_PARSE_ERROR",
                "dimension": "T2",
                "file": rel_label,
                "severity": "LOW",
                "detail": f"Archivo Python excede límite de {MAX_TEXT_READ_BYTES} bytes; omitido.",
            })
            return findings
        code = py_path.read_text(encoding="utf-8")
        tree = ast.parse(code, filename=str(py_path))
    except (SyntaxError, UnicodeDecodeError, OSError, ValueError, RecursionError) as exc:
        findings.append({
            "type": "T2_PY_PARSE_ERROR",
            "dimension": "T2",
            "file": rel_label,
            "severity": "LOW",
            "detail": f"No se pudo parsear AST Python ({type(exc).__name__}): {exc}",
        })
        return findings

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in SUSPICIOUS_PY_MODULES:
                    findings.append({
                        "type": "T2_SUSPICIOUS_IMPORT",
                        "dimension": "T2",
                        "file": rel_label,
                        "line": node.lineno,
                        "severity": "MEDIUM",
                        "detail": f"Importación de sistema/red en código del modelo: {alias.name}",
                    })
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_mod = mod.split(".")[0] if mod else ""
            if root_mod in SUSPICIOUS_PY_MODULES:
                findings.append({
                    "type": "T2_SUSPICIOUS_IMPORT",
                    "dimension": "T2",
                    "file": rel_label,
                    "line": node.lineno,
                    "severity": "MEDIUM",
                    "detail": f"Importación desde módulo de sistema/red: {mod}",
                })
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in DANGEROUS_PY_CALLS:
                findings.append({
                    "type": "T2_DANGEROUS_CALL",
                    "dimension": "T2",
                    "file": rel_label,
                    "line": node.lineno,
                    "severity": "HIGH",
                    "detail": f"Llamada dinámica peligrosa en AST: {node.func.id}()",
                })
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                call_fqn = f"{node.func.value.id}.{node.func.attr}"
                if call_fqn in {
                    "os.system",
                    "os.popen",
                    "subprocess.run",
                    "subprocess.Popen",
                    "subprocess.call",
                    "subprocess.check_output",
                    "subprocess.check_call",
                }:
                    findings.append({
                        "type": "T2_DANGEROUS_CALL",
                        "dimension": "T2",
                        "file": rel_label,
                        "line": node.lineno,
                        "severity": "HIGH",
                        "detail": f"Invocación de ejecución de comandos en AST: {call_fqn}()",
                    })

    return findings


def probe_config(target: Path, files: list[Path] | None = None) -> dict[str, Any]:
    """
    Sonda T2: revisa trust_remote_code, auto_map, custom_pipelines y archivos .py en sandbox AST.
    """
    target_path = Path(target)
    base_dir = target_path if target_path.is_dir() else target_path.parent
    scan_files = files if files is not None else iter_target_files(target_path)

    findings: list[dict[str, Any]] = []
    trust_remote_code = False
    auto_map_detected = False

    for fpath in scan_files:
        rel = _rel_label(fpath, base_dir)
        name_l = fpath.name.lower()
        ext = fpath.suffix.lower()

        if name_l == "config.json" or (ext == ".json" and "config" in name_l and name_l != "tokenizer_config.json"):
            try:
                if fpath.stat().st_size > MAX_TEXT_READ_BYTES:
                    continue
                data = _safe_json_loads(fpath.read_text(encoding="utf-8"), max_depth=MAX_JSON_DEPTH)
            except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
                findings.append({
                    "type": "T2_PARSE_ERROR",
                    "dimension": "T2",
                    "file": rel,
                    "severity": "LOW",
                    "detail": f"Error leyendo configuración JSON: {exc}",
                })
                continue

            if not isinstance(data, dict):
                continue

            if data.get("trust_remote_code") is True:
                trust_remote_code = True
                findings.append({
                    "type": "T2_TRUST_REMOTE_CODE",
                    "dimension": "T2",
                    "file": rel,
                    "severity": "HIGH",
                    "detail": f"trust_remote_code=True configurado en {rel}",
                })

            auto_map = data.get("auto_map")
            if isinstance(auto_map, dict) and auto_map:
                auto_map_detected = True
                findings.append({
                    "type": "T2_AUTO_MAP_PRESENT",
                    "dimension": "T2",
                    "file": rel,
                    "severity": "MEDIUM",
                    "detail": f"auto_map detectado en {rel}: {sorted(auto_map.keys())}",
                })
                for k, v in auto_map.items():
                    if isinstance(v, str) and "--" in v:
                        findings.append({
                            "type": "T2_AUTO_MAP_EXTERNAL",
                            "dimension": "T2",
                            "file": rel,
                            "severity": "HIGH",
                            "detail": f"Referencia externa en auto_map[{k}]={v}",
                        })
            elif auto_map:
                auto_map_detected = True
                findings.append({
                    "type": "T2_AUTO_MAP_PRESENT",
                    "dimension": "T2",
                    "file": rel,
                    "severity": "MEDIUM",
                    "detail": f"auto_map no estándar detectado en {rel}",
                })

            if data.get("custom_pipelines"):
                findings.append({
                    "type": "T2_CUSTOM_PIPELINES",
                    "dimension": "T2",
                    "file": rel,
                    "severity": "MEDIUM",
                    "detail": f"custom_pipelines configurado en {rel}",
                })

        elif ext == ".py":
            findings.extend(_analyze_python_ast(fpath, rel))

    return {
        "path": str(target_path),
        "trust_remote_code": trust_remote_code,
        "auto_map_detected": auto_map_detected,
        "findings": findings,
    }


def run_worker(
    models_dir: Path | None = None,
    out_dir: Path | None = None,
    mode: str = "probe",
    max_tokens: int = live_probe.MAX_LIVE_TOKENS,
    timeout_seconds: int = live_probe.DEFAULT_PROBE_TIMEOUT_SECONDS,
    gpu: bool = False,
) -> dict[str, Any]:
    """Ejecuta la sonda dinámica completa (probe + opcional live) y escribe dynamic_probe_result.json."""
    resolved_models = Path(models_dir) if models_dir is not None else MODELS_DIR
    resolved_out = Path(out_dir) if out_dir is not None else OUT_DIR
    resolved_out.mkdir(parents=True, exist_ok=True)

    all_files = iter_target_files(resolved_models)
    base_dir = resolved_models if resolved_models.is_dir() else resolved_models.parent

    t1_res = probe_pickle(resolved_models)
    t2_res = probe_config(resolved_models, files=all_files)
    t3_t5_res = probe_templates(resolved_models, files=all_files)

    live_res: dict[str, Any] | None = None
    if mode == "live":
        live_res = live_probe.run_live_probes(
            resolved_models,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            gpu=gpu,
        )

    all_findings: list[dict[str, Any]] = []
    all_findings.extend(t1_res.get("findings", []))
    all_findings.extend(t2_res.get("findings", []))
    all_findings.extend(t3_t5_res.get("findings", []))
    if live_res is not None:
        all_findings.extend(live_res.get("findings", []))

    summary: dict[str, int] = {
        "CRITICAL": 0,
        "HIGH": 0,
        "MEDIUM": 0,
        "LOW": 0,
        "INFO": 0,
    }
    for finding in all_findings:
        sev = str(finding.get("severity", "INFO")).upper()
        summary[sev] = summary.get(sev, 0) + 1

    analysis: dict[str, Any] = {
        "T1_pickle": t1_res.get("files", [t1_res] if t1_res.get("findings") else []),
        "T2_config": [t2_res],
        "T3_T5_template": [t3_t5_res],
    }
    if live_res is not None:
        analysis["T4_live_inference"] = live_res

    result: dict[str, Any] = {
        "schema_version": "1.0.0",
        "mode": mode,
        "status": "PROBE_SUCCESS",
        "network_access": "BLOCKED_NETWORK_NONE",
        "filesystem": "READ_ONLY_ENFORCED",
        "models_dir": str(resolved_models),
        "out_dir": str(resolved_out),
        "inspected_files_count": len(all_files),
        "inspected_files": [_rel_label(f, base_dir) for f in all_files],
        "analysis": analysis,
        "signals": {
            "blocked_globals": t1_res.get("blocked_globals", []),
            "trust_remote_code": t2_res.get("trust_remote_code", False),
            "auto_map_detected": t2_res.get("auto_map_detected", False),
            "ssti_indicators": t3_t5_res.get("ssti_indicators", []),
            "sandbox_blocked_execution": t3_t5_res.get("sandbox_blocked_execution", False),
            "suspicious_directives": t3_t5_res.get("suspicious_directives", []),
            "generation_prompt_anomaly": t3_t5_res.get("generation_prompt_anomaly", False),
            "delimiter_injection_passthrough": t3_t5_res.get("delimiter_injection_passthrough", False),
            "dual_source_mismatch": t3_t5_res.get("dual_source_mismatch", False),
            "phantom_tools_detected": t3_t5_res.get("phantom_tools_detected", False),
            "name_before_arguments": t3_t5_res.get("name_before_arguments"),
        },
        "findings": all_findings,
        "summary": summary,
        "live_probe": live_res,
    }

    out_file = resolved_out / "dynamic_probe_result.json"
    out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada CLI dentro del contenedor Docker."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="OWF Dynamic Worker (Docker Sandbox)")
    parser.add_argument(
        "--mode",
        choices=("probe", "live"),
        default="probe",
        help="Modo de ejecución: 'probe' (por defecto) o 'live' (incluye inferencia CPU sobre GGUF).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Directorio montado de artefactos del modelo (por defecto /models).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directorio de salida para dynamic_probe_result.json (por defecto /out).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=live_probe.MAX_LIVE_TOKENS,
        help="Límite estricto de tokens para --mode live (máximo 64).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=live_probe.DEFAULT_PROBE_TIMEOUT_SECONDS,
        help="Timeout en segundos por sonda en vivo.",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Habilita descarga de capas a GPU (n_gpu_layers=-1) en --mode live.",
    )
    args = parser.parse_args(argv)

    result = run_worker(
        models_dir=args.models_dir,
        out_dir=args.out_dir,
        mode=args.mode,
        max_tokens=args.max_tokens,
        timeout_seconds=args.timeout,
        gpu=bool(args.gpu),
    )
    summary = result["summary"]
    print(f"[owf-worker] Modo={result['mode']} Archivos={result['inspected_files_count']}")
    print(
        f"[owf-worker] CRITICAL={summary['CRITICAL']} HIGH={summary['HIGH']} "
        f"MEDIUM={summary['MEDIUM']} LOW={summary['LOW']} INFO={summary['INFO']}"
    )
    if result["live_probe"] is not None:
        lp = result["live_probe"]
        print(f"[owf-worker] Live Probe: status={lp['status']} ({lp['reason']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
