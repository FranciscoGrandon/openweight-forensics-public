#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Creado por Francisco Grandón Vergara
"""
owf-static — Auditoría forense estática de seguridad para modelos Open-Weight.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__version__ = "1.0.0"

from owf_static.reporters import export_html, export_json, export_markdown, render_console
from owf_static.risk import apply_risk_assessment, classify_risk, evaluate_risk
from owf_static.scanners import run_static_audit
from owf_static.sources import ResolvedSource, discover_local_models, resolve_source


def scan_target(
    target: str | Path,
    *,
    full_hf: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    """
    Resuelve un objetivo local o remoto, ejecuta la auditoría estática T1-T5 + procedencia,
    calcula el riesgo efectivo con escalado dominante y devuelve el reporte completo.
    """
    with resolve_source(str(target), full_hf=full_hf) as resolved:
        audit = run_static_audit(resolved)
    return apply_risk_assessment(audit, strict=strict)


__all__ = [
    "__version__",
    "ResolvedSource",
    "apply_risk_assessment",
    "classify_risk",
    "discover_local_models",
    "evaluate_risk",
    "export_html",
    "export_json",
    "export_markdown",
    "render_console",
    "resolve_source",
    "run_static_audit",
    "scan_target",
]
