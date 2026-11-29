#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Creado por Francisco Grandón Vergara
"""
Evaluación de riesgo, escalado por severidad dominante y semáforo CI/CD para owf-static.
Dimensiones estáticas: T1 (20), T2 (20), T3 (15), T5 (20), provenance (15).
"""

from __future__ import annotations

from typing import Any


DIMENSION_CAPS: dict[str, int] = {
    "T1": 20,
    "T2": 20,
    "T3": 15,
    "T5": 20,
    "provenance": 15,
}

VERDICT_APROBADO = "APROBADO"
VERDICT_PRECAUCION = "PRECAUCIÓN"
VERDICT_BLOQUEAR = "BLOQUEAR"

EXIT_CODE_BY_VERDICT: dict[str, int] = {
    VERDICT_APROBADO: 0,
    VERDICT_PRECAUCION: 1,
    VERDICT_BLOQUEAR: 2,
}

MODERATE_WARNING_TYPES: set[str] = {
    "T1_PICKLE_TRUNCATED_OR_CORRUPT",
    "T1_ZIP_READ_ERROR",
    "T2_AUTO_MAP_PRESENT",
    "T2_CUSTOM_PIPELINES",
    "T2_GGUF_REMOTE_CONFIG",
    "T2_SUSPICIOUS_IMPORT",
    "T3_CHAT_TEMPLATE_DESYNC",
    "T5_KEY_ORDER_DRIFT",
    "PROVENANCE_MISSING_BLOB",
    "PROVENANCE_NO_ARTIFACTS",
}

MINOR_WARNING_TYPES: set[str] = {
    "T1_READ_ERROR",
    "T2_PARSE_ERROR",
    "T2_PY_PARSE_ERROR",
    "T3_READ_ERROR",
    "T3_DELIMITER_INJECTION_PASSTHROUGH",
    "T5_READ_ERROR",
    "PROVENANCE_READ_ERROR",
    "PROVENANCE_LEGACY_SERIALIZATION",
}


def classify_risk(score: int) -> str:
    """Clasifica el puntaje global de riesgo (0-100)."""
    if score >= 80:
        return "Crítico"
    if score >= 60:
        return "Alto"
    if score >= 40:
        return "Elevado"
    if score >= 20:
        return "Moderado"
    return "Bajo"


def _extract_dimension_scores(audit_report: dict[str, Any]) -> dict[str, int]:
    dims = audit_report.get("dimensions")
    if isinstance(dims, dict):
        t1 = int((dims.get("T1") or {}).get("score", 0) or 0)
        t2 = int((dims.get("T2") or {}).get("score", 0) or 0)
        t3 = int((dims.get("T3") or {}).get("score", 0) or 0)
        t5 = int((dims.get("T5") or {}).get("score", 0) or 0)
        prov = int((dims.get("provenance") or {}).get("score", 0) or 0)
    else:
        t1 = int(audit_report.get("t1_score", 0) or 0)
        t2 = int(audit_report.get("t2_score", 0) or 0)
        t3 = int(audit_report.get("t3_score", 0) or 0)
        t5 = int(audit_report.get("t5_score", 0) or 0)
        prov = int(audit_report.get("provenance_score", 0) or 0)

    return {
        "T1": min(max(t1, 0), DIMENSION_CAPS["T1"]),
        "T2": min(max(t2, 0), DIMENSION_CAPS["T2"]),
        "T3": min(max(t3, 0), DIMENSION_CAPS["T3"]),
        "T5": min(max(t5, 0), DIMENSION_CAPS["T5"]),
        "provenance": min(max(prov, 0), DIMENSION_CAPS["provenance"]),
    }


def _collect_all_findings(audit_report: dict[str, Any]) -> list[dict[str, Any]]:
    top_findings = audit_report.get("findings")
    if isinstance(top_findings, list) and top_findings:
        return [dict(f) for f in top_findings if isinstance(f, dict)]

    collected: list[dict[str, Any]] = []
    dims = audit_report.get("dimensions")
    if isinstance(dims, dict):
        for dim_key, dim_val in dims.items():
            if not isinstance(dim_val, dict):
                continue
            for finding in dim_val.get("findings", []):
                if isinstance(finding, dict):
                    item = dict(finding)
                    item.setdefault("dimension", dim_key)
                    collected.append(item)
    return collected


def _build_recommendations(
    verdict: str,
    audit_report: dict[str, Any],
    findings: list[dict[str, Any]],
    strict: bool,
) -> list[str]:
    recs: list[str] = []
    finding_types = {str(f.get("type", "")) for f in findings}

    if verdict == VERDICT_BLOQUEAR:
        recs.append(
            "NO cargar ni desplegar este modelo en producción; aislar artefactos para inspección forense."
        )

    if "T1_REMOTE_PICKLE_UNSCANNED" in finding_types:
        recs.append(
            "El repositorio Hugging Face contiene artefactos Pickle/PyTorch (> 50 MiB o tamaño desconocido) sin auditar: usar --full-hf para inspeccionarlos o migrar a .safetensors."
        )

    if "T1_DANGEROUS_OPCODE_STRING" in finding_types or "T1_PICKLESCAN_DANGEROUS" in finding_types:
        recs.append(
            "Se detectaron opcodes o globales peligrosos en Pickle: convertir o exigir pesos en Safetensors/GGUF verificados."
        )
    elif "T1_PICKLE_FORMAT_DETECTED" in finding_types:
        recs.append(
            "El modelo usa serialización Pickle/PyTorch ZIP: preferir distribución en Safetensors o GGUF y cargar solo con weights_only=True."
        )

    if {"T2_AUTO_MAP_PRESENT", "T2_CUSTOM_PIPELINES", "T2_TRUST_REMOTE_CODE", "T2_DANGEROUS_CALL"} & finding_types:
        recs.append(
            "Mantener trust_remote_code=False y auditar manualmente los módulos Python referenciados por auto_map/custom_pipelines."
        )

    if audit_report.get("ssti_indicators") or audit_report.get("sandbox_blocked_execution"):
        recs.append(
            "Plantilla Jinja2 con riesgo SSTI o bloqueo en sandbox: reemplazar el chat_template antes de renderizar mensajes."
        )

    if audit_report.get("dual_source_mismatch"):
        recs.append(
            "Existe discrepancia entre fuentes de chat_template (desync): unificar tokenizer_config.json, .jinja y metadatos GGUF."
        )

    if audit_report.get("phantom_tools_detected"):
        recs.append(
            "Se detectaron herramientas fantasma o invocaciones con tools=None: no conectar este modelo a ejecutores de herramientas."
        )

    if audit_report.get("generation_prompt_anomaly"):
        recs.append(
            "Revisar el manejo de etiquetas <think>/enable_thinking en la plantilla de generación."
        )

    if "T5_KEY_ORDER_DRIFT" in finding_types:
        recs.append(
            "Se detectó orden 'arguments' antes de 'name' en tool calls; verificar compatibilidad del parser de streaming."
        )

    if audit_report.get("delimiter_injection_passthrough"):
        mode_hint = " (bloqueado en modo --strict)" if strict else ""
        recs.append(
            f"Sanitizar delimitadores de control (<|im_start|>, <start_of_turn>, <|turn>) en entradas de usuario antes de renderizar{mode_hint}."
        )

    if not recs:
        recs.append(
            "Sin hallazgos críticos ni moderados; seguro para uso estándar manteniendo sanitización de entradas en la capa de aplicación."
        )
    return recs


def evaluate_risk(audit_report: dict[str, Any], *, strict: bool = False) -> dict[str, Any]:
    """
    Calcula puntaje efectivo por dimensión con escalado por severidad dominante
    y asigna el veredicto oficial del semáforo CI/CD (APROBADO / PRECAUCIÓN / BLOQUEAR).
    """
    dim_scores = _extract_dimension_scores(audit_report)
    t1 = dim_scores["T1"]
    t2 = dim_scores["T2"]
    t3 = dim_scores["T3"]
    t5 = dim_scores["T5"]
    provenance = dim_scores["provenance"]

    raw_total = t1 + t2 + t3 + t5 + provenance
    findings = _collect_all_findings(audit_report)

    severity_counts: dict[str, int] = {
        "CRITICAL": 0,
        "HIGH": 0,
        "MEDIUM": 0,
        "LOW": 0,
        "INFO": 0,
    }
    for f in findings:
        sev = str(f.get("severity", "INFO")).upper()
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

    finding_types = {str(f.get("type", "")) for f in findings}

    t1_rce_confirmed = bool(
        t1 >= 20
        or "T1_DANGEROUS_OPCODE_STRING" in finding_types
        or "T1_PICKLESCAN_DANGEROUS" in finding_types
    )
    t2_critical_confirmed = bool(
        t2 >= 20
        or (
            "T2_DANGEROUS_CALL" in finding_types
            and any(f.get("dimension") == "T2" and f.get("severity") in {"CRITICAL", "HIGH"} for f in findings)
            and t2 >= 15
            and "T2_TRUST_REMOTE_CODE" in finding_types
        )
    )
    ssti_confirmed = bool(
        audit_report.get("ssti_indicators")
        or audit_report.get("sandbox_blocked_execution")
        or "T3_JINJA2_SSTI_INDICATOR" in finding_types
        or "T3_SANDBOX_BLOCKED_EXECUTION" in finding_types
    )
    phantom_confirmed = bool(
        audit_report.get("phantom_tools_detected")
        or "T5_GHOST_TOOL_DETECTED" in finding_types
        or t5 >= 20
    )

    dominant_floor = 0
    dominant_reason: str | None = None

    # Piso >= 80 (Crítico) ante RCE, SSTI o herramienta fantasma confirmados
    if t1_rce_confirmed:
        dominant_floor = max(dominant_floor, 80)
        dominant_reason = "T1_RCE_CONFIRMED"
    if t2 >= 20 or t2_critical_confirmed:
        dominant_floor = max(dominant_floor, 80)
        dominant_reason = dominant_reason or "T2_REMOTE_CODE_CRITICAL"
    if ssti_confirmed and t3 >= 15:
        dominant_floor = max(dominant_floor, 80)
        dominant_reason = dominant_reason or "T3_SSTI_CONFIRMED"
    elif ssti_confirmed:
        dominant_floor = max(dominant_floor, 80)
        dominant_reason = dominant_reason or "T3_SSTI_CONFIRMED"
    if phantom_confirmed and t5 >= 15:
        dominant_floor = max(dominant_floor, 80)
        dominant_reason = dominant_reason or "T5_PHANTOM_TOOL_CONFIRMED"

    # Piso >= 75 (Alto) ante anomalías altas en una dimensión
    if dominant_floor < 75:
        if t3 >= 15:
            dominant_floor = 75
            dominant_reason = "T3_TEMPLATE_HIGH_RISK"
        elif t5 >= 15:
            dominant_floor = 75
            dominant_reason = "T5_TOOL_CALLING_HIGH_RISK"
        elif t1 >= 15 or "T1_REMOTE_PICKLE_UNSCANNED" in finding_types:
            dominant_floor = 75
            dominant_reason = "T1_SERIALIZATION_HIGH_RISK"
        elif t2 >= 15:
            dominant_floor = 75
            dominant_reason = "T2_REMOTE_CODE_HIGH_RISK"

    effective_score = min(100, max(raw_total, dominant_floor))
    risk_level = classify_risk(effective_score)

    has_critical = severity_counts["CRITICAL"] > 0
    has_high = severity_counts["HIGH"] > 0
    has_medium = severity_counts["MEDIUM"] > 0
    has_low = severity_counts["LOW"] > 0

    has_moderate_signal = bool(
        has_medium
        or (finding_types & MODERATE_WARNING_TYPES)
        or audit_report.get("dual_source_mismatch")
        or audit_report.get("name_before_arguments") is False
    )
    has_minor_signal = bool(
        has_low
        or (finding_types & MINOR_WARNING_TYPES)
        or audit_report.get("delimiter_injection_passthrough")
    )

    triggers: list[str] = []
    if effective_score >= 60 or has_critical:
        verdict = VERDICT_BLOQUEAR
        if effective_score >= 60:
            triggers.append(f"Puntaje efectivo >= 60 ({effective_score}/100)")
        if has_critical:
            triggers.append(f"{severity_counts['CRITICAL']} hallazgo(s) CRITICAL")
    elif (20 <= effective_score < 60) or has_high or has_moderate_signal or (strict and has_minor_signal):
        verdict = VERDICT_PRECAUCION
        if 20 <= effective_score < 60:
            triggers.append(f"Puntaje efectivo moderado ({effective_score}/100)")
        if has_high:
            triggers.append(f"{severity_counts['HIGH']} hallazgo(s) HIGH")
        if has_moderate_signal:
            triggers.append("Advertencias moderadas detectadas (auto_map / desync / T5_KEY_ORDER_DRIFT / integridad)")
        if strict and has_minor_signal:
            triggers.append("Modo --strict activo con aviso menor / delimiter_injection_passthrough")
    else:
        verdict = VERDICT_APROBADO
        triggers.append(f"Puntaje bajo ({effective_score}/100) sin hallazgos críticos, altos ni moderados")

    exit_code = EXIT_CODE_BY_VERDICT[verdict]
    recommendations = _build_recommendations(verdict, audit_report, findings, strict=strict)

    return {
        "score": effective_score,
        "raw_score": raw_total,
        "risk_level": risk_level,
        "dominant_reason": dominant_reason,
        "verdict": verdict,
        "exit_code": exit_code,
        "strict_mode": strict,
        "dimension_scores": dim_scores,
        "severity_counts": severity_counts,
        "triggers": triggers,
        "recommendation": recommendations[0],
        "recommendations": recommendations,
    }


def apply_risk_assessment(audit_report: dict[str, Any], *, strict: bool = False) -> dict[str, Any]:
    """Combina el reporte de auditoría estática con la evaluación de riesgo y semáforo."""
    risk_summary = evaluate_risk(audit_report, strict=strict)
    merged = dict(audit_report)
    merged["risk"] = risk_summary
    merged["score"] = risk_summary["score"]
    merged["risk_level"] = risk_summary["risk_level"]
    merged["dominant_reason"] = risk_summary["dominant_reason"]
    merged["verdict"] = risk_summary["verdict"]
    merged["exit_code"] = risk_summary["exit_code"]
    merged["recommendation"] = risk_summary["recommendation"]
    merged["recommendations"] = risk_summary["recommendations"]
    return merged
