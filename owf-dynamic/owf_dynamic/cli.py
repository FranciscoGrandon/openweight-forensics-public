#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Creado por Francisco Grandón Vergara
"""
Interfaz de línea de comandos (CLI) para owf-dynamic.
Subcomandos: scan, build-image, doctor, version.
Reutiliza los exportadores de owf_static.reporters (render_console, export_json,
export_markdown, export_html).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any, Sequence

from owf_dynamic import __version__
from owf_dynamic.docker_runner import (
    IMAGE_LIVE,
    IMAGE_PROBE,
    build_docker_image,
    check_docker_available,
    run_dynamic_audit,
)


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(errors="replace")
        except (OSError, ValueError):
            print("[owf-dynamic] Aviso configurando stdout.", file=sys.stderr)
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(errors="replace")
        except (OSError, ValueError):
            print("[owf-dynamic] Aviso configurando stderr.", file=sys.stderr)


def _supports_utf8(stream: Any) -> bool:
    enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
    return enc in {"utf8", "utf8sig"}


def _json_ensure_ascii(stream: Any = None) -> bool:
    """Usa ensure_ascii=True cuando stdout no soporta UTF-8 (ej. consola Windows cp1252)."""
    target = sys.stdout if stream is None else stream
    encoding = getattr(target, "encoding", None) or ""
    return "utf" not in encoding.lower()


def _slugify_target(target: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(target).strip())
    cleaned = cleaned.strip("._-")
    return cleaned[:80] or "model"


def _get_static_reporters() -> tuple[Any, Any, Any, Any]:
    """Importa los exportadores oficiales desde owf_static.reporters."""
    try:
        from owf_static.reporters import (  # type: ignore[import-not-found]
            export_html,
            export_json,
            export_markdown,
            render_console,
        )
    except ImportError as exc:
        raise ImportError(
            "Se requiere 'owf-static>=1.0.0' para renderizar y exportar reportes."
        ) from exc
    return render_console, export_json, export_markdown, export_html


def _pkg_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="owf-dynamic",
        description=(
            "Auditoría dinámica aislada en contenedores Docker endurecidos para modelos Open-Weight "
            "(sonda de artefactos por defecto + inferencia adversarial CPU opcional)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"owf-dynamic {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<comando>")

    # scan
    scan_parser = subparsers.add_parser(
        "scan",
        help="Ejecuta análisis estático (owf-static) + sonda dinámica aislada en Docker.",
    )
    scan_parser.add_argument(
        "target",
        help="Ruta local, ollama:<modelo:tag>, lmstudio:<modelo>, hf:<org/repo>, URL Hugging Face u org/repo.",
    )
    scan_parser.add_argument(
        "--live-inference",
        action="store_true",
        help="Activa pruebas adversariales en vivo sobre GGUF en CPU dentro del contenedor (--mode live).",
    )
    scan_parser.add_argument(
        "--gpu",
        action="store_true",
        help="Habilita --gpus all opcional en Docker (solo efectivo junto a --live-inference).",
    )
    scan_parser.add_argument(
        "--build-image",
        action="store_true",
        help="Construye automáticamente la imagen Docker (probe o live) antes de ejecutar.",
    )
    scan_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Ejecuta análisis estático y devuelve el plan y comando Docker endurecido sin invocar docker run.",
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
        help="Directorio de salida para reportes exportados (por defecto: ./owf_reports).",
    )
    scan_parser.add_argument(
        "--strict",
        action="store_true",
        help="Eleva el semáforo ante avisos menores o delimiter_injection_passthrough.",
    )
    scan_parser.add_argument(
        "--full-hf",
        action="store_true",
        help="Descarga el repositorio HF completo (útil para --live-inference sobre GGUF remoto).",
    )
    scan_parser.add_argument(
        "--json",
        dest="json_stdout",
        action="store_true",
        help="Imprime el reporte completo en JSON puro por stdout.",
    )

    # build-image
    build_parser = subparsers.add_parser(
        "build-image",
        help="Construye la imagen Docker endurecida (owf-dynamic-probe:1.0 u owf-dynamic-live:1.0).",
    )
    build_parser.add_argument(
        "--live",
        action="store_true",
        help="Construye la imagen con llama-cpp-python y huggingface_hub para --live-inference.",
    )
    build_parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Fuerza reconstrucción sin caché de Docker.",
    )

    # doctor
    doc_parser = subparsers.add_parser(
        "doctor",
        help="Diagnostica el entorno Python, dependencias OWF, Docker daemon e imágenes locales.",
    )
    doc_parser.add_argument(
        "--json",
        dest="json_stdout",
        action="store_true",
        help="Imprime el diagnóstico completo en formato JSON.",
    )

    # version
    ver_parser = subparsers.add_parser(
        "version",
        help="Muestra la versión de owf-dynamic.",
    )
    ver_parser.add_argument(
        "--json",
        dest="json_stdout",
        action="store_true",
        help="Muestra la versión en formato JSON.",
    )

    return parser


def _render_dynamic_console_addon(report: dict[str, Any]) -> None:
    """Imprime resumen adicional de confinamiento Docker, sonda dinámica e inferencia en vivo."""
    status = str(report.get("status") or "-")
    mode = str(report.get("mode") or "probe")
    cmd_str = str(report.get("docker_command_str") or "")
    dyn = report.get("dynamic_probe") if isinstance(report.get("dynamic_probe"), dict) else None
    live = report.get("live_probe") if isinstance(report.get("live_probe"), dict) else None

    if importlib.util.find_spec("rich") is not None and _supports_utf8(sys.stdout):
        from rich.console import Console
        from rich.panel import Panel

        console = Console(file=sys.stdout, highlight=False)
        lines: list[str] = [
            f"Estado Dinámico: {status} | Modo: {mode}",
        ]
        if report.get("dry_run"):
            lines.append(f"Imagen Docker:   {report.get('docker_image')}")
            lines.append(f"Comando Docker:  {cmd_str}")
            for step in report.get("plan") or []:
                lines.append(f"  {step}")
        elif dyn is not None:
            summ = dyn.get("summary") or {}
            lines.append(
                f"Sonda Contenedor: archivos={dyn.get('inspected_files_count', 0)} | "
                f"CRITICAL={summ.get('CRITICAL', 0)} HIGH={summ.get('HIGH', 0)} "
                f"MEDIUM={summ.get('MEDIUM', 0)} LOW={summ.get('LOW', 0)}"
            )
            lines.append(f"Aislamiento:     {dyn.get('network_access')} | {dyn.get('filesystem')}")
        if live is not None:
            lines.append(
                f"Inferencia Viva: {live.get('status')} | {live.get('reason')} "
                f"(probes={live.get('probes_executed', 0)}, compromised={live.get('probes_compromised', 0)})"
            )
        for warn in report.get("warnings") or []:
            lines.append(f"Aviso:           {warn}")
        console.print(Panel("\n".join(lines), title="OWF-Dynamic — Confinamiento Docker", border_style="cyan"))
        return

    print("-" * 72)
    print(f"OWF-Dynamic | Estado: {status} | Modo: {mode}")
    if report.get("dry_run"):
        print(f"Imagen: {report.get('docker_image')}")
        print(f"Comando: {cmd_str}")
    elif dyn is not None:
        summ = dyn.get("summary") or {}
        print(
            f"Sonda Contenedor: archivos={dyn.get('inspected_files_count', 0)} "
            f"CRITICAL={summ.get('CRITICAL', 0)} HIGH={summ.get('HIGH', 0)} "
            f"MEDIUM={summ.get('MEDIUM', 0)} LOW={summ.get('LOW', 0)}"
        )
    if live is not None:
        print(f"Inferencia Viva: {live.get('status')} | {live.get('reason')}")
    for warn in report.get("warnings") or []:
        print(f"[AVISO] {warn}")
    print("-" * 72)


def _handle_scan(args: argparse.Namespace) -> int:
    try:
        render_console, export_json, export_markdown, export_html = _get_static_reporters()
        report = run_dynamic_audit(
            args.target,
            live_inference=bool(args.live_inference),
            gpu=bool(args.gpu),
            build_image=bool(args.build_image),
            dry_run=bool(args.dry_run),
            strict=bool(args.strict),
            full_hf=bool(args.full_hf),
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError, ImportError) as exc:
        err_payload = {
            "ok": False,
            "error": str(exc),
            "target": args.target,
            "verdict": "ERROR",
            "exit_code": 3,
        }
        if args.json_stdout:
            print(json.dumps(err_payload, indent=2, ensure_ascii=_json_ensure_ascii()))
        else:
            print(f"[ERROR] No se pudo completar la auditoría dinámica para '{args.target}': {exc}", file=sys.stderr)
        return 3

    fmt = str(args.format).lower()
    exported_paths: list[Path] = []
    if fmt in {"json", "md", "html", "all"}:
        out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (Path.cwd() / "owf_reports").resolve()
        slug = _slugify_target(str(report.get("label") or args.target))
        if fmt in {"json", "all"}:
            exported_paths.append(export_json(report, out_dir / f"{slug}_owf_dynamic_report.json"))
        if fmt in {"md", "all"}:
            exported_paths.append(export_markdown(report, out_dir / f"{slug}_owf_dynamic_report.md"))
        if fmt in {"html", "all"}:
            exported_paths.append(export_html(report, out_dir / f"{slug}_owf_dynamic_report.html"))

    if args.json_stdout:
        out_report = dict(report)
        if exported_paths:
            out_report["exported_files"] = [str(p) for p in exported_paths]
        print(json.dumps(out_report, indent=2, ensure_ascii=_json_ensure_ascii()))
        return int(report.get("exit_code", 0))

    if not report.get("ok", True):
        print(f"[ERROR] {report.get('status')}: {report.get('error')}", file=sys.stderr)
        if report.get("instructions"):
            print(f"[INSTRUCCIONES] {report['instructions']}", file=sys.stderr)
        if report.get("static_audit"):
            print("[INFO] Resultado previo del análisis estático (owf-static):", file=sys.stderr)
            render_console(report["static_audit"])
        for ep in exported_paths:
            print(f"[+] Reporte exportado: {ep}")
        return int(report.get("exit_code", 3))

    render_console(report)
    _render_dynamic_console_addon(report)
    for ep in exported_paths:
        print(f"[+] Reporte exportado: {ep}")

    return int(report.get("exit_code", 0))


def _handle_build_image(args: argparse.Namespace) -> int:
    mode = "live" if args.live else "probe"
    print(f"[*] Construyendo imagen Docker endurecida ({IMAGE_LIVE if mode == 'live' else IMAGE_PROBE})...")
    res = build_docker_image(mode=mode, no_cache=bool(args.no_cache))
    if res["ok"]:
        print(f"[+] Imagen construida exitosamente: {res['image']}")
        return 0
    print(f"[ERROR] No se pudo construir la imagen '{res['image']}': {res.get('error')}", file=sys.stderr)
    if res.get("instructions"):
        print(f"[INSTRUCCIONES] {res['instructions']}", file=sys.stderr)
    return 1


def _handle_doctor(args: argparse.Namespace) -> int:
    docker_status = check_docker_available()
    diag: dict[str, Any] = {
        "name": "owf-dynamic",
        "version": __version__,
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        },
        "dependencies": {
            "owf-static": {
                "installed": importlib.util.find_spec("owf_static") is not None,
                "version": _pkg_version("owf-static"),
            },
            "rich": {
                "installed": importlib.util.find_spec("rich") is not None,
                "version": _pkg_version("rich"),
            },
            "jinja2": {
                "installed": importlib.util.find_spec("jinja2") is not None,
                "version": _pkg_version("jinja2"),
            },
        },
        "docker": docker_status,
        "healthy": bool(
            docker_status["available"]
            and importlib.util.find_spec("owf_static") is not None
        ),
    }

    if args.json_stdout:
        print(json.dumps(diag, indent=2, ensure_ascii=_json_ensure_ascii()))
        return 0

    if importlib.util.find_spec("rich") is not None and _supports_utf8(sys.stdout):
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table

        console = Console(file=sys.stdout, highlight=False)
        table = Table(title=f"OWF-Dynamic Doctor (v{__version__})", show_header=True)
        table.add_column("Componente", style="bold")
        table.add_column("Estado")
        table.add_column("Detalle")

        table.add_row("Sistema / Python", "OK", f"{diag['python']['platform']} | Python {diag['python']['version']}")
        for dep_name, dep_info in diag["dependencies"].items():
            st = "OK" if dep_info["installed"] else "FALTA"
            ver = dep_info["version"] or ("disponible" if dep_info["installed"] else "no instalado")
            table.add_row(f"Paquete {dep_name}", st, str(ver))

        table.add_row(
            "Docker CLI",
            "OK" if docker_status["docker_installed"] else "NO",
            str(docker_status["version"] or docker_status["error"] or "-"),
        )
        table.add_row(
            "Docker Daemon",
            "OK" if docker_status["daemon_running"] else "NO",
            str(docker_status["server_version"] or docker_status["error"] or "inactivo"),
        )
        imgs = docker_status.get("images") or {}
        table.add_row(f"Imagen {IMAGE_PROBE}", "LISTA" if imgs.get("probe") else "FALTA", "owf-dynamic build-image")
        table.add_row(f"Imagen {IMAGE_LIVE}", "LISTA" if imgs.get("live") else "FALTA", "owf-dynamic build-image --live")
        console.print(table)
        if docker_status.get("instructions"):
            console.print(Panel(str(docker_status["instructions"]), title="Acción recomendada", border_style="yellow"))
        return 0

    print(f"=== OWF-Dynamic Doctor (v{__version__}) ===")
    print(f"Sistema:        {diag['python']['platform']} | Python {diag['python']['version']}")
    for dep_name, dep_info in diag["dependencies"].items():
        print(f"Dependencia:    {dep_name} -> {'OK' if dep_info['installed'] else 'FALTA'} ({dep_info['version'] or '-'})")
    print(f"Docker CLI:     {'OK' if docker_status['docker_installed'] else 'NO'} ({docker_status['version'] or '-'})")
    print(f"Docker Daemon:  {'OK' if docker_status['daemon_running'] else 'NO'} ({docker_status['server_version'] or '-'})")
    imgs = docker_status.get("images") or {}
    print(f"Imagen probe:   {'LISTA' if imgs.get('probe') else 'FALTA'} ({IMAGE_PROBE})")
    print(f"Imagen live:    {'LISTA' if imgs.get('live') else 'FALTA'} ({IMAGE_LIVE})")
    if docker_status.get("instructions"):
        print(f"Instrucciones:  {docker_status['instructions']}")
    return 0


def _handle_version(args: argparse.Namespace) -> int:
    static_ver = _pkg_version("owf-static")
    if getattr(args, "json_stdout", False):
        print(
            json.dumps(
                {"name": "owf-dynamic", "version": __version__, "owf_static_version": static_ver},
                ensure_ascii=_json_ensure_ascii(),
            )
        )
    else:
        suffix = f" (owf-static {static_ver})" if static_ver else ""
        print(f"owf-dynamic {__version__}{suffix}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada principal del CLI owf-dynamic."""
    _configure_stdio()
    parser = _build_parser()
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        parser.print_help()
        return 0

    parsed = parser.parse_args(args_list)
    if parsed.command == "scan":
        return _handle_scan(parsed)
    if parsed.command == "build-image":
        return _handle_build_image(parsed)
    if parsed.command == "doctor":
        return _handle_doctor(parsed)
    if parsed.command == "version":
        return _handle_version(parsed)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
