#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Creado por Francisco Grandón Vergara
"""
Generadores de reportes para owf-static: consola (Rich + fallback ASCII),
JSON, Markdown y HTML autocontenido en paleta clara limpia con escape XSS.
"""

from __future__ import annotations

import html
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, TextIO


_HAS_RICH = importlib.util.find_spec("rich") is not None


def _supports_utf8(stream: TextIO) -> bool:
    enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
    return enc in {"utf8", "utf8sig"}


def _format_bytes(num_bytes: int) -> str:
    value = float(max(0, int(num_bytes or 0)))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{int(value)} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _verdict_ascii_label(verdict: str) -> str:
    if verdict == "PRECAUCIÓN":
        return "PRECAUCION"
    return verdict


def _sanitize_ascii(text: str) -> str:
    return text.encode("ascii", errors="replace").decode("ascii")


def _sanitize_for_stream(text: str, stream: TextIO) -> str:
    if _supports_utf8(stream):
        return text
    enc = getattr(stream, "encoding", None) or "ascii"
    try:
        text.encode(enc, errors="strict")
        return text
    except (UnicodeEncodeError, LookupError):
        return _sanitize_ascii(text)


def _select_display_findings(report: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """Muestra primero todos los hallazgos accionables y resume exceso de INFO."""
    findings = list(report.get("findings") or [])
    non_info = [f for f in findings if str(f.get("severity", "INFO")).upper() != "INFO"]
    info_only = [f for f in findings if str(f.get("severity", "INFO")).upper() == "INFO"]
    if len(info_only) <= 5:
        return non_info + info_only, 0
    return non_info + info_only[:5], len(info_only) - 5


def render_console(report: dict[str, Any], stream: TextIO | None = None) -> None:
    """Renderiza el reporte en terminal usando Rich si UTF-8 está disponible, o fallback ASCII."""
    out = stream if stream is not None else sys.stdout
    verdict = str(report.get("verdict") or "DESCONOCIDO")
    score = int(report.get("score", 0) or 0)
    risk_level = str(report.get("risk_level") or "Bajo")
    exit_code = int(report.get("exit_code", 0) or 0)
    label = str(report.get("label") or report.get("target") or "-")
    source_type = str(report.get("source_type") or "-")
    formats = ", ".join(report.get("formats_detected") or []) or "Ninguno"
    files_scanned = int(report.get("files_scanned", 0) or 0)
    total_size = _format_bytes(int(report.get("total_size_bytes", 0) or 0))
    dominant_reason = report.get("dominant_reason")
    recommendations = list(report.get("recommendations") or [])

    risk_info = report.get("risk") if isinstance(report.get("risk"), dict) else {}
    dim_scores = risk_info.get("dimension_scores") if isinstance(risk_info.get("dimension_scores"), dict) else {}
    dims = report.get("dimensions") if isinstance(report.get("dimensions"), dict) else {}

    display_findings, hidden_info_count = _select_display_findings(report)

    if _HAS_RICH and _supports_utf8(out):
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        console = Console(file=out, highlight=False)
        color_map = {
            "APROBADO": "green",
            "PRECAUCIÓN": "yellow",
            "BLOQUEAR": "red",
        }
        badge_color = color_map.get(verdict, "cyan")

        header_text = Text()
        header_text.append(f"SEMÁFORO: {verdict} ", style=f"bold {badge_color}")
        header_text.append(f"(exit_code={exit_code})\n", style="bold")
        header_text.append(f"Objetivo:   {label}\n")
        header_text.append(f"Origen:     {source_type} | Archivos: {files_scanned} ({total_size})\n")
        header_text.append(f"Formatos:   {formats}\n")
        header_text.append(f"Puntaje:    {score}/100 ({risk_level})", style=f"bold {badge_color}")
        if dominant_reason:
            header_text.append(f" | Severidad dominante: {dominant_reason}", style="bold red")

        console.print(Panel(header_text, title="OWF-Static — Auditoría Forense Estática", border_style=badge_color))

        dim_table = Table(title="Puntaje por Dimensión", show_header=True)
        dim_table.add_column("Dimensión", style="bold")
        dim_table.add_column("Puntaje", justify="right")
        dim_table.add_column("Máximo", justify="right")
        dim_table.add_column("Hallazgos", justify="right")

        for key, title, cap in (
            ("T1", "T1 Serialización", 20),
            ("T2", "T2 Código Remoto y Metadatos", 20),
            ("T3", "T3 Chat Template", 15),
            ("T5", "T5 Tool Calling", 20),
            ("provenance", "Procedencia e Integridad", 15),
        ):
            dval = dims.get(key) if isinstance(dims.get(key), dict) else {}
            sc = int(dim_scores.get(key, dval.get("score", 0)) or 0)
            fcnt = len(dval.get("findings", []) or [])
            dim_table.add_row(title, str(sc), str(cap), str(fcnt))
        console.print(dim_table)

        if display_findings:
            ftable = Table(title="Hallazgos Detectados", show_header=True)
            ftable.add_column("Severidad", style="bold")
            ftable.add_column("Dim")
            ftable.add_column("Tipo")
            ftable.add_column("Archivo")
            ftable.add_column("Detalle")
            sev_styles = {
                "CRITICAL": "bold red",
                "HIGH": "red",
                "MEDIUM": "yellow",
                "LOW": "cyan",
                "INFO": "dim",
            }
            for f in display_findings:
                sev = str(f.get("severity", "INFO")).upper()
                ftable.add_row(
                    Text(sev, style=sev_styles.get(sev, "")),
                    str(f.get("dimension", "-")),
                    str(f.get("type", "-")),
                    str(f.get("file", "-")),
                    str(f.get("detail", "-")),
                )
            console.print(ftable)
            if hidden_info_count > 0:
                console.print(f"  (+ {hidden_info_count} hallazgos INFO adicionales omitidos en consola; usa --format json/html para ver todos)")

        rec_lines = "\n".join(f"- {r}" for r in recommendations) if recommendations else "-"
        console.print(Panel(rec_lines, title="Recomendación Accionable", border_style=badge_color))
        return

    # Fallback ASCII puro para consolas Windows sin UTF-8 o sin Rich
    verdict_ascii = _verdict_ascii_label(verdict)
    lines: list[str] = [
        "=" * 72,
        f"OWF-Static | SEMAFORO: [{verdict_ascii}] (exit_code={exit_code})",
        "=" * 72,
        f"Objetivo:   {_sanitize_ascii(label)}",
        f"Origen:     {_sanitize_ascii(source_type)} | Archivos: {files_scanned} ({total_size})",
        f"Formatos:   {_sanitize_ascii(formats)}",
        f"Puntaje:    {score}/100 ({_sanitize_ascii(risk_level)})"
        + (f" | Dominante: {_sanitize_ascii(str(dominant_reason))}" if dominant_reason else ""),
        "-" * 72,
        "Dimensiones:",
    ]
    for key, title, cap in (
        ("T1", "T1 Serializacion", 20),
        ("T2", "T2 Codigo Remoto/Config", 20),
        ("T3", "T3 Chat Template", 15),
        ("T5", "T5 Tool Calling", 20),
        ("provenance", "Procedencia/Integridad", 15),
    ):
        dval = dims.get(key) if isinstance(dims.get(key), dict) else {}
        sc = int(dim_scores.get(key, dval.get("score", 0)) or 0)
        fcnt = len(dval.get("findings", []) or [])
        lines.append(f"  - {title:<26}: {sc:>2}/{cap:<2} (hallazgos={fcnt})")

    lines.append("-" * 72)
    lines.append("Hallazgos:")
    if not display_findings:
        lines.append("  (sin hallazgos)")
    else:
        for f in display_findings:
            sev = str(f.get("severity", "INFO")).upper()
            fdim = _sanitize_ascii(str(f.get("dimension", "-")))
            ftype = _sanitize_ascii(str(f.get("type", "-")))
            ffile = _sanitize_ascii(str(f.get("file", "-")))
            fdet = _sanitize_ascii(str(f.get("detail", "-")))
            lines.append(f"  [{sev}] ({fdim}) {ftype} | {ffile}: {fdet}")
        if hidden_info_count > 0:
            lines.append(f"  ... (+{hidden_info_count} hallazgos INFO omitidos)")

    lines.append("-" * 72)
    lines.append("Recomendacion accionable:")
    for rec in recommendations:
        lines.append(f"  * {_sanitize_ascii(str(rec))}")
    lines.append("=" * 72)
    out.write("\n".join(lines) + "\n")


def render_discover_console(models: list[dict[str, Any]], stream: TextIO | None = None) -> None:
    """Renderiza en terminal el listado de modelos descubiertos localmente."""
    out = stream if stream is not None else sys.stdout
    if not models:
        out.write(
            _sanitize_for_stream(
                "No se encontraron modelos en cache local (Ollama, LM Studio ni Hugging Face).\n",
                out,
            )
        )
        return

    if _HAS_RICH and _supports_utf8(out):
        from rich.console import Console
        from rich.table import Table

        console = Console(file=out, highlight=False)
        table = Table(title=f"Modelos Locales Descubiertos ({len(models)})", show_header=True)
        table.add_column("Proveedor", style="bold")
        table.add_column("Modelo")
        table.add_column("Objetivo CLI (owf-static scan)")
        table.add_column("Archivos", justify="right")
        table.add_column("Tamaño", justify="right")
        for m in models:
            table.add_row(
                str(m.get("provider", "-")),
                str(m.get("name", "-")),
                str(m.get("target", "-")),
                str(m.get("files_count", 0)),
                _format_bytes(int(m.get("size_bytes", 0) or 0)),
            )
        console.print(table)
        return

    lines = [f"Modelos Locales Descubiertos ({len(models)}):", "-" * 72]
    for m in models:
        lines.append(
            f"- [{_sanitize_ascii(str(m.get('provider', '-')))}] "
            f"{_sanitize_ascii(str(m.get('name', '-')))} | "
            f"target={_sanitize_ascii(str(m.get('target', '-')))} | "
            f"archivos={m.get('files_count', 0)} | "
            f"tamano={_format_bytes(int(m.get('size_bytes', 0) or 0))}"
        )
    out.write("\n".join(lines) + "\n")


def export_json(report: dict[str, Any], path: str | Path) -> Path:
    """Exporta el reporte completo en formato JSON UTF-8."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def export_markdown(report: dict[str, Any], path: str | Path) -> Path:
    """Exporta el reporte de auditoría en formato Markdown legible."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    verdict = str(report.get("verdict") or "DESCONOCIDO")
    score = int(report.get("score", 0) or 0)
    risk_level = str(report.get("risk_level") or "Bajo")
    exit_code = int(report.get("exit_code", 0) or 0)
    formats = ", ".join(report.get("formats_detected") or []) or "Ninguno"
    dims = report.get("dimensions") if isinstance(report.get("dimensions"), dict) else {}
    risk_info = report.get("risk") if isinstance(report.get("risk"), dict) else {}
    dim_scores = risk_info.get("dimension_scores") if isinstance(risk_info.get("dimension_scores"), dict) else {}
    findings = list(report.get("findings") or [])
    recommendations = list(report.get("recommendations") or [])

    md_lines: list[str] = [
        "# Creado por Francisco Grandón Vergara",
        "",
        "# Reporte de Auditoría Forense Estática — `owf-static`",
        "",
        f"- **Semáforo:** `{verdict}` (`exit_code={exit_code}`)",
        f"- **Puntaje efectivo:** `{score}/100` (`{risk_level}`)",
        f"- **Objetivo:** `{report.get('target', '-')}` (`{report.get('label', '-')}`)",
        f"- **Tipo de fuente:** `{report.get('source_type', '-')}`",
        f"- **Formatos detectados:** `{formats}`",
        f"- **Archivos analizados:** `{report.get('files_scanned', 0)}` ({_format_bytes(int(report.get('total_size_bytes', 0) or 0))})",
        f"- **Fecha UTC:** `{report.get('audited_at_utc', '-')}`",
    ]
    if report.get("dominant_reason"):
        md_lines.append(f"- **Razón de severidad dominante:** `{report['dominant_reason']}`")

    md_lines.extend([
        "",
        "## Desglose por Dimensión",
        "",
        "| Dimensión | Puntaje | Máximo | Hallazgos |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for key, title, cap in (
        ("T1", "T1 — Serialización", 20),
        ("T2", "T2 — Código Remoto y Metadatos", 20),
        ("T3", "T3 — Chat Template", 15),
        ("T5", "T5 — Tool Calling", 20),
        ("provenance", "Procedencia e Integridad", 15),
    ):
        dval = dims.get(key) if isinstance(dims.get(key), dict) else {}
        sc = int(dim_scores.get(key, dval.get("score", 0)) or 0)
        fcnt = len(dval.get("findings", []) or [])
        md_lines.append(f"| {title} | {sc} | {cap} | {fcnt} |")

    md_lines.extend([
        "",
        "## Indicadores de Seguridad T3 / T5",
        "",
        f"- `ssti_indicators`: `{report.get('ssti_indicators', [])}`",
        f"- `sandbox_blocked_execution`: `{report.get('sandbox_blocked_execution', False)}`",
        f"- `suspicious_directives`: `{report.get('suspicious_directives', [])}`",
        f"- `generation_prompt_anomaly`: `{report.get('generation_prompt_anomaly', False)}`",
        f"- `dual_source_mismatch`: `{report.get('dual_source_mismatch', False)}`",
        f"- `delimiter_injection_passthrough`: `{report.get('delimiter_injection_passthrough', False)}`",
        f"- `phantom_tools_detected`: `{report.get('phantom_tools_detected', False)}`",
        f"- `name_before_arguments`: `{report.get('name_before_arguments', None)}`",
        "",
        "## Hallazgos",
        "",
    ])

    if not findings:
        md_lines.append("_Sin hallazgos registrados._")
    else:
        md_lines.extend([
            "| Severidad | Dimensión | Tipo | Archivo | Detalle |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for f in findings:
            sev = str(f.get("severity", "INFO")).upper()
            dim = str(f.get("dimension", "-")).replace("|", "\\|")
            ftype = str(f.get("type", "-")).replace("|", "\\|")
            ffile = str(f.get("file", "-")).replace("|", "\\|")
            fdet = str(f.get("detail", "-")).replace("|", "\\|").replace("\n", " ")
            md_lines.append(f"| `{sev}` | `{dim}` | `{ftype}` | `{ffile}` | {fdet} |")

    md_lines.extend([
        "",
        "## Recomendaciones Accionables",
        "",
    ])
    for rec in recommendations:
        md_lines.append(f"- {rec}")

    md_lines.extend([
        "",
        "---",
        "_Generado por `owf-static` v1.0.0 — Creado por Francisco Grandón Vergara_",
    ])

    out_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return out_path


def export_html(report: dict[str, Any], path: str | Path) -> Path:
    """Exporta reporte visual HTML5 autocontenido en paleta clara limpia y escape XSS."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _esc(val: Any) -> str:
        return html.escape("" if val is None else str(val), quote=True)

    verdict = str(report.get("verdict") or "DESCONOCIDO")
    score = int(report.get("score", 0) or 0)
    risk_level = str(report.get("risk_level") or "Bajo")
    exit_code = int(report.get("exit_code", 0) or 0)
    target = str(report.get("target") or "-")
    label = str(report.get("label") or target)
    source_type = str(report.get("source_type") or "-")
    formats = ", ".join(report.get("formats_detected") or []) or "Ninguno"
    files_scanned = int(report.get("files_scanned", 0) or 0)
    total_size = _format_bytes(int(report.get("total_size_bytes", 0) or 0))
    audited_at = str(report.get("audited_at_utc") or "-")
    dominant_reason = report.get("dominant_reason")

    verdict_class_map = {
        "APROBADO": "verdict-approved",
        "PRECAUCIÓN": "verdict-caution",
        "BLOQUEAR": "verdict-block",
    }
    verdict_cls = verdict_class_map.get(verdict, "verdict-caution")

    dims = report.get("dimensions") if isinstance(report.get("dimensions"), dict) else {}
    risk_info = report.get("risk") if isinstance(report.get("risk"), dict) else {}
    dim_scores = risk_info.get("dimension_scores") if isinstance(risk_info.get("dimension_scores"), dict) else {}

    dim_cards_html: list[str] = []
    for key, title, cap in (
        ("T1", "T1 Serialización", 20),
        ("T2", "T2 Código Remoto y Metadatos", 20),
        ("T3", "T3 Chat Template", 15),
        ("T5", "T5 Tool Calling", 20),
        ("provenance", "Procedencia e Integridad", 15),
    ):
        dval = dims.get(key) if isinstance(dims.get(key), dict) else {}
        sc = int(dim_scores.get(key, dval.get("score", 0)) or 0)
        pct = min(100, int(round((sc / cap) * 100))) if cap > 0 else 0
        bar_cls = "bar-ok" if sc == 0 else ("bar-warn" if pct < 75 else "bar-crit")
        fcnt = len(dval.get("findings", []) or [])
        dim_cards_html.append(
            f'<div class="dim-card">'
            f'<div class="dim-header"><span>{_esc(title)}</span><strong>{sc}/{cap}</strong></div>'
            f'<div class="progress-track"><div class="progress-fill {bar_cls}" style="width: {pct}%"></div></div>'
            f'<div class="dim-meta">Hallazgos registrados: {fcnt}</div>'
            f"</div>"
        )

    flag_items = [
        ("SSTI Indicadores", ", ".join(report.get("ssti_indicators") or []) or "Ninguno", bool(report.get("ssti_indicators"))),
        ("Sandbox Bloqueado", str(bool(report.get("sandbox_blocked_execution"))), bool(report.get("sandbox_blocked_execution"))),
        ("Directivas Ocultas", ", ".join(report.get("suspicious_directives") or []) or "Ninguna", bool(report.get("suspicious_directives"))),
        ("Anomalía Gen Prompt", str(bool(report.get("generation_prompt_anomaly"))), bool(report.get("generation_prompt_anomaly"))),
        ("Desync Multi-Fuente", str(bool(report.get("dual_source_mismatch"))), bool(report.get("dual_source_mismatch"))),
        ("Delimiter Passthrough", str(bool(report.get("delimiter_injection_passthrough"))), bool(report.get("delimiter_injection_passthrough"))),
        ("Herramientas Fantasma", str(bool(report.get("phantom_tools_detected"))), bool(report.get("phantom_tools_detected"))),
        ("Orden name/arguments", str(report.get("name_before_arguments")), report.get("name_before_arguments") is False),
    ]
    flags_html = "\n".join(
        f'<div class="flag-item {"flag-alert" if is_bad else "flag-ok"}">'
        f'<div class="flag-label">{_esc(fname)}</div>'
        f'<div class="flag-val">{_esc(fval)}</div>'
        f"</div>"
        for fname, fval, is_bad in flag_items
    )

    findings = list(report.get("findings") or [])
    if findings:
        rows_html = []
        for f in findings:
            sev = str(f.get("severity", "INFO")).upper()
            sev_cls = f"sev-{sev.lower()}" if sev in {"CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"} else "sev-info"
            rows_html.append(
                "<tr>"
                f'<td><span class="sev-badge {sev_cls}">{_esc(sev)}</span></td>'
                f'<td><code>{_esc(f.get("dimension", "-"))}</code></td>'
                f'<td><code>{_esc(f.get("type", "-"))}</code></td>'
                f'<td class="mono-cell">{_esc(f.get("file", "-"))}</td>'
                f'<td>{_esc(f.get("detail", "-"))}</td>'
                "</tr>"
            )
        findings_table_html = (
            "<table><thead><tr>"
            "<th>Severidad</th><th>Dimensión</th><th>Tipo</th><th>Archivo</th><th>Detalle</th>"
            "</tr></thead><tbody>"
            + "\n".join(rows_html)
            + "</tbody></table>"
        )
    else:
        findings_table_html = '<p class="empty-msg">Sin hallazgos registrados.</p>'

    recs = list(report.get("recommendations") or [])
    recs_html = "\n".join(f"<li>{_esc(r)}</li>" for r in recs) if recs else "<li>Sin recomendaciones adicionales.</li>"

    dominant_badge = (
        f'<span class="meta-pill meta-alert">Severidad dominante: {_esc(dominant_reason)}</span>'
        if dominant_reason
        else ""
    )

    document = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Reporte OWF-Static — {_esc(label)}</title>
  <style>
    :root {{
      --bg-page: #F8FAFC;
      --bg-card: #FFFFFF;
      --bg-subtle: #F1F5F9;
      --border: #E2E8F0;
      --text-main: #0F172A;
      --text-muted: #475569;
      --green-fg: #15803D;
      --green-bg: #DCFCE7;
      --green-bd: #86EFAC;
      --amber-fg: #B45309;
      --amber-bg: #FEF3C7;
      --amber-bd: #FCD34D;
      --red-fg: #B91C1C;
      --red-bg: #FEE2E2;
      --red-bd: #FCA5A5;
      --blue-fg: #1D4ED8;
      --blue-bg: #DBEAFE;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      background-color: var(--bg-page);
      color: var(--text-main);
      font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
      line-height: 1.5;
    }}
    .container {{
      max-width: 1120px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 20px;
    }}
    .card {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 24px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }}
    .hero {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }}
    h1 {{
      margin: 0 0 6px 0;
      font-size: 1.45rem;
      color: var(--text-main);
    }}
    h2 {{
      margin: 0 0 14px 0;
      font-size: 1.1rem;
      color: var(--text-main);
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }}
    .subtitle {{
      color: var(--text-muted);
      font-size: 0.92rem;
      word-break: break-all;
    }}
    .verdict-box {{
      padding: 14px 20px;
      border-radius: 10px;
      border: 2px solid;
      min-width: 240px;
      text-align: center;
    }}
    .verdict-approved {{
      color: var(--green-fg);
      background: var(--green-bg);
      border-color: var(--green-bd);
    }}
    .verdict-caution {{
      color: var(--amber-fg);
      background: var(--amber-bg);
      border-color: var(--amber-bd);
    }}
    .verdict-block {{
      color: var(--red-fg);
      background: var(--red-bg);
      border-color: var(--red-bd);
    }}
    .verdict-title {{
      font-size: 1.35rem;
      font-weight: 700;
      letter-spacing: 0.03em;
    }}
    .verdict-score {{
      font-size: 0.95rem;
      font-weight: 600;
      margin-top: 4px;
    }}
    .meta-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }}
    .meta-pill {{
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 10px;
      font-size: 0.84rem;
      color: var(--text-main);
    }}
    .meta-alert {{
      background: var(--red-bg);
      border-color: var(--red-bd);
      color: var(--red-fg);
      font-weight: 600;
    }}
    .dim-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 14px;
    }}
    .dim-card {{
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
    }}
    .dim-header {{
      display: flex;
      justify-content: space-between;
      font-size: 0.9rem;
      margin-bottom: 8px;
    }}
    .progress-track {{
      width: 100%;
      height: 8px;
      background: #E2E8F0;
      border-radius: 999px;
      overflow: hidden;
    }}
    .progress-fill {{ height: 100%; }}
    .bar-ok {{ background: #22C55E; }}
    .bar-warn {{ background: #F59E0B; }}
    .bar-crit {{ background: #EF4444; }}
    .dim-meta {{
      margin-top: 6px;
      font-size: 0.8rem;
      color: var(--text-muted);
    }}
    .flag-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 10px;
    }}
    .flag-item {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      background: var(--bg-page);
    }}
    .flag-alert {{
      background: var(--amber-bg);
      border-color: var(--amber-bd);
    }}
    .flag-label {{
      font-size: 0.78rem;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .flag-val {{
      font-weight: 600;
      font-size: 0.92rem;
      margin-top: 2px;
      word-break: break-word;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: var(--bg-subtle);
      color: var(--text-main);
      font-weight: 600;
    }}
    tbody tr:nth-child(even) {{
      background: #F8FAFC;
    }}
    .mono-cell {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.82rem;
      word-break: break-all;
    }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      background: var(--bg-subtle);
      padding: 2px 5px;
      border-radius: 4px;
      font-size: 0.82rem;
    }}
    .sev-badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
    }}
    .sev-critical {{ background: var(--red-bg); color: var(--red-fg); border: 1px solid var(--red-bd); }}
    .sev-high {{ background: #FFEDD5; color: #C2410C; border: 1px solid #FDBA74; }}
    .sev-medium {{ background: var(--amber-bg); color: var(--amber-fg); border: 1px solid var(--amber-bd); }}
    .sev-low {{ background: var(--blue-bg); color: var(--blue-fg); border: 1px solid #93C5FD; }}
    .sev-info {{ background: var(--bg-subtle); color: var(--text-muted); border: 1px solid var(--border); }}
    .rec-list {{
      margin: 0;
      padding-left: 20px;
    }}
    .rec-list li {{ margin-bottom: 6px; }}
    .footer {{
      text-align: center;
      color: var(--text-muted);
      font-size: 0.82rem;
      padding: 6px 0 12px 0;
    }}
  </style>
</head>
<body>
  <div class="container">
    <div class="card">
      <div class="hero">
        <div>
          <h1>Auditoría Forense Estática — OWF-Static</h1>
          <div class="subtitle"><strong>Objetivo:</strong> {_esc(label)} (<code>{_esc(target)}</code>)</div>
          <div class="meta-row">
            <span class="meta-pill">Fuente: {_esc(source_type)}</span>
            <span class="meta-pill">Formatos: {_esc(formats)}</span>
            <span class="meta-pill">Archivos: {files_scanned} ({_esc(total_size)})</span>
            <span class="meta-pill">Fecha UTC: {_esc(audited_at)}</span>
            {dominant_badge}
          </div>
        </div>
        <div class="verdict-box {verdict_cls}">
          <div class="verdict-title">{_esc(verdict)}</div>
          <div class="verdict-score">Riesgo: {score}/100 ({_esc(risk_level)}) &middot; exit={exit_code}</div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Puntaje por Dimensión</h2>
      <div class="dim-grid">
        {"".join(dim_cards_html)}
      </div>
    </div>

    <div class="card">
      <h2>Indicadores de Seguridad T3 / T5</h2>
      <div class="flag-grid">
        {flags_html}
      </div>
    </div>

    <div class="card">
      <h2>Recomendaciones Accionables</h2>
      <ul class="rec-list">
        {recs_html}
      </ul>
    </div>

    <div class="card">
      <h2>Detalle de Hallazgos ({len(findings)})</h2>
      {findings_table_html}
    </div>

    <div class="footer">
      Generado por <strong>owf-static</strong> v1.0.0 &mdash; Creado por Francisco Grandón Vergara
    </div>
  </div>
</body>
</html>
"""
    out_path.write_text(document, encoding="utf-8")
    return out_path
