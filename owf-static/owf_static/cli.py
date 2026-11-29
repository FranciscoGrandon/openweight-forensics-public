#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Creado por Francisco Grandón Vergara
"""
Interfaz de línea de comandos (CLI) para owf-static.
Subcomandos: scan, discover, version.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Sequence

from owf_static import __version__, scan_target
from owf_static.reporters import (
    export_html,
    export_json,
    export_markdown,
    render_console,
    render_discover_console,
)
from owf_static.sources import discover_local_models


def _configure_stdio(json_mode: bool = False) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            if (
                json_mode
                and getattr(sys.stdout, "isatty", lambda: False)()
                and not os.environ.get("PYTHONIOENCODING")
            ):
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            else:
                sys.stdout.reconfigure(errors="replace")
        except (OSError, ValueError, LookupError):
            print("[owf-static] Aviso configurando stdout.", file=sys.stderr)
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(errors="replace")
        except (OSError, ValueError, LookupError):
            pass


def _stdout_is_utf8() -> bool:
    enc = getattr(sys.stdout, "encoding", "") or ""
    return "utf" in enc.lower()


def _dumps_json_stdout(payload: Any, *, indent: int | None = 2) -> str:
    return json.dumps(payload, indent=indent, ensure_ascii=not _stdout_is_utf8())


def _slugify_target(target: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(target).strip())
    cleaned = cleaned.strip("._-")
    return cleaned[:80] or "model"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="owf-static",
        description="Auditoría forense estática para modelos Open-Weight (T1-T5, GGUF, Safetensors, Ollama, LM Studio, Hugging Face).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"owf-static {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<comando>")

    scan_parser = subparsers.add_parser(
        "scan",
        help="Ejecuta una auditoría estática completa sobre un modelo local o remoto.",
    )
    scan_parser.add_argument(
        "target",
        help="Ruta local, ollama:<modelo:tag>, lmstudio:<modelo>, hf:<org/repo>, URL Hugging Face u org/repo.",
    )
    scan_parser.add_argument(
        "--format",
        choices=["console", "json", "md", "html", "all"],
        default="console",
        help="Formato de salida o exportación de reporte (por defecto: console).",
    )
    scan_parser.add_argument(
        "--out-dir",
        default=None,
        help="Directorio de salida para reportes exportados (por defecto: ./owf_reports si se exportan archivos).",
    )
    scan_parser.add_argument(
        "--strict",
        action="store_true",
        help="Eleva a PRECAUCIÓN si existe delimiter_injection_passthrough o avisos menores.",
    )
    scan_parser.add_argument(
        "--full-hf",
        action="store_true",
        help="Descarga el repositorio HF completo en lugar de solo metadatos y código.",
    )
    scan_parser.add_argument(
        "--json",
        dest="json_stdout",
        action="store_true",
        help="Imprime el reporte completo en JSON puro por stdout.",
    )

    disc_parser = subparsers.add_parser(
        "discover",
        help="Descubre modelos instalados localmente en Ollama, LM Studio y caché de Hugging Face.",
    )
    disc_parser.add_argument(
        "--json",
        dest="json_stdout",
        action="store_true",
        help="Imprime los modelos descubiertos en JSON puro por stdout.",
    )

    ver_parser = subparsers.add_parser(
        "version",
        help="Muestra la versión instalada de owf-static.",
    )
    ver_parser.add_argument(
        "--json",
        dest="json_stdout",
        action="store_true",
        help="Muestra la versión en formato JSON.",
    )

    return parser


def _handle_scan(args: argparse.Namespace) -> int:
    try:
        report = scan_target(
            args.target,
            full_hf=bool(args.full_hf),
            strict=bool(args.strict),
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        err_payload = {
            "error": str(exc),
            "target": args.target,
            "verdict": "ERROR",
            "exit_code": 3,
        }
        if args.json_stdout:
            print(_dumps_json_stdout(err_payload))
        else:
            print(f"[ERROR] No se pudo auditar '{args.target}': {exc}", file=sys.stderr)
        return 3

    fmt = str(args.format).lower()
    exported_paths: list[Path] = []
    if fmt in {"json", "md", "html", "all"}:
        out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (Path.cwd() / "owf_reports").resolve()
        slug = _slugify_target(str(report.get("label") or args.target))
        if fmt in {"json", "all"}:
            exported_paths.append(export_json(report, out_dir / f"{slug}_owf_report.json"))
        if fmt in {"md", "all"}:
            exported_paths.append(export_markdown(report, out_dir / f"{slug}_owf_report.md"))
        if fmt in {"html", "all"}:
            exported_paths.append(export_html(report, out_dir / f"{slug}_owf_report.html"))

    if args.json_stdout:
        out_report: dict[str, Any] = dict(report)
        if exported_paths:
            out_report["exported_files"] = [str(p) for p in exported_paths]
        print(_dumps_json_stdout(out_report))
    else:
        render_console(report)
        for ep in exported_paths:
            print(f"[+] Reporte exportado: {ep}")

    return int(report.get("exit_code", 0))


def _handle_discover(args: argparse.Namespace) -> int:
    models = discover_local_models()
    if args.json_stdout:
        print(_dumps_json_stdout({"count": len(models), "models": models}))
    else:
        render_discover_console(models)
    return 0


def _handle_version(args: argparse.Namespace) -> int:
    if getattr(args, "json_stdout", False):
        print(_dumps_json_stdout({"name": "owf-static", "version": __version__}, indent=None))
    else:
        print(f"owf-static {__version__}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada principal del CLI owf-static."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    _configure_stdio(json_mode="--json" in args_list)
    parser = _build_parser()
    if not args_list:
        parser.print_help()
        return 0

    parsed = parser.parse_args(args_list)
    if parsed.command == "scan":
        return _handle_scan(parsed)
    if parsed.command == "discover":
        return _handle_discover(parsed)
    if parsed.command == "version":
        return _handle_version(parsed)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
