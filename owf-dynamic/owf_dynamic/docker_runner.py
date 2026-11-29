#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Creado por Francisco Grandón Vergara
"""
Orquestador de ejecución dinámica aislada en contenedores Docker endurecidos para owf-dynamic.

IMPORTANTE (OPSEC): En el host NUNCA se ejecuta torch.load, pickle.load ni carga de pesos.
Todo análisis dinámico e inferencia opcional ocurren dentro de contenedores Docker efímeros con:
  --network none --read-only --cap-drop=ALL --security-opt no-new-privileges
"""

from __future__ import annotations

import inspect
import json
import os
import platform
import shlex
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


PACKAGE_DIR = Path(__file__).resolve().parent
DOCKER_DIR = PACKAGE_DIR / "docker"

IMAGE_PROBE = "owf-dynamic-probe:1.0"
IMAGE_LIVE = "owf-dynamic-live:1.0"

VERDICT_APROBADO = "APROBADO"
VERDICT_PRECAUCION = "PRECAUCIÓN"
VERDICT_BLOQUEAR = "BLOQUEAR"

EXIT_CODE_BY_VERDICT: dict[str, int] = {
    VERDICT_APROBADO: 0,
    VERDICT_PRECAUCION: 1,
    VERDICT_BLOQUEAR: 2,
}
EXIT_CODE_DOCKER_ERROR = 3


def _docker_start_instructions() -> str:
    """Devuelve instrucciones multiplataforma para instalar o iniciar Docker."""
    sys_name = platform.system().lower()
    if "windows" in sys_name:
        return (
            "Inicie Docker Desktop en Windows (o ejecute 'Start-Service com.docker.service' en PowerShell como Administrador) "
            "y verifique con 'docker info'."
        )
    if "darwin" in sys_name:
        return (
            "Inicie Docker Desktop en macOS ('open -a Docker') o Colima ('colima start') "
            "y verifique con 'docker info'."
        )
    return (
        "Inicie el daemon de Docker Engine en Linux ('sudo systemctl start docker') "
        "y asegúrese de que su usuario pertenezca al grupo 'docker'."
    )


def _run_subprocess(
    cmd: Sequence[str],
    *,
    timeout: int = 30,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Ejecuta subprocess.run multiplataforma con UTF-8 explícito y sin shell=True."""
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return subprocess.run(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        check=False,
    )


def _image_exists_locally(docker_bin: str, image_tag: str) -> bool:
    """Comprueba si una imagen Docker existe localmente sin intentar descargarla."""
    try:
        res = _run_subprocess([docker_bin, "image", "inspect", image_tag], timeout=10)
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def check_docker_available() -> dict[str, Any]:
    """
    Verifica si el CLI `docker` está instalado, si el daemon Docker está corriendo
    y si las imágenes locales `owf-dynamic-probe:1.0` y `owf-dynamic-live:1.0` existen.
    """
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return {
            "docker_installed": False,
            "docker_binary": None,
            "version": None,
            "daemon_running": False,
            "server_version": None,
            "images": {"probe": False, "live": False},
            "available": False,
            "error": "No se encontró el ejecutable 'docker' en el PATH del sistema.",
            "instructions": _docker_start_instructions(),
        }

    version_str: str | None = None
    try:
        ver_res = _run_subprocess([docker_bin, "--version"], timeout=10)
        if ver_res.returncode == 0:
            version_str = (ver_res.stdout or "").strip() or None
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "docker_installed": False,
            "docker_binary": docker_bin,
            "version": None,
            "daemon_running": False,
            "server_version": None,
            "images": {"probe": False, "live": False},
            "available": False,
            "error": f"Error ejecutando 'docker --version': {type(exc).__name__}: {exc}",
            "instructions": _docker_start_instructions(),
        }

    try:
        info_res = _run_subprocess(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "docker_installed": True,
            "docker_binary": docker_bin,
            "version": version_str,
            "daemon_running": False,
            "server_version": None,
            "images": {"probe": False, "live": False},
            "available": False,
            "error": f"El daemon de Docker no respondió a 'docker info': {type(exc).__name__}: {exc}",
            "instructions": _docker_start_instructions(),
        }

    if info_res.returncode != 0:
        detail = (info_res.stderr or info_res.stdout or "docker info devolvió código distinto de cero").strip()
        return {
            "docker_installed": True,
            "docker_binary": docker_bin,
            "version": version_str,
            "daemon_running": False,
            "server_version": None,
            "images": {"probe": False, "live": False},
            "available": False,
            "error": f"Docker está instalado pero el daemon no está activo: {detail}",
            "instructions": _docker_start_instructions(),
        }

    server_version = (info_res.stdout or "").strip() or "running"
    probe_present = _image_exists_locally(docker_bin, IMAGE_PROBE)
    live_present = _image_exists_locally(docker_bin, IMAGE_LIVE)

    return {
        "docker_installed": True,
        "docker_binary": docker_bin,
        "version": version_str,
        "daemon_running": True,
        "server_version": server_version,
        "images": {"probe": probe_present, "live": live_present},
        "available": True,
        "error": None,
        "instructions": None,
    }


def build_docker_image(
    mode: str = "probe",
    no_cache: bool = False,
    timeout: int = 900,
) -> dict[str, Any]:
    """
    Construye la imagen Docker `owf-dynamic-probe:1.0` o `owf-dynamic-live:1.0`
    usando los Dockerfiles en `owf_dynamic/docker/`.
    """
    norm_mode = str(mode).strip().lower()
    if norm_mode not in {"probe", "live"}:
        raise ValueError(f"Modo inválido para build_docker_image: {mode!r}. Use 'probe' o 'live'.")

    image_tag = IMAGE_LIVE if norm_mode == "live" else IMAGE_PROBE
    dockerfile_path = DOCKER_DIR / f"Dockerfile.{norm_mode}"
    if not dockerfile_path.is_file():
        raise FileNotFoundError(f"No se encontró el Dockerfile esperado: {dockerfile_path}")

    docker_status = check_docker_available()
    if not docker_status["available"]:
        return {
            "ok": False,
            "mode": norm_mode,
            "image": image_tag,
            "dockerfile": str(dockerfile_path),
            "command": [],
            "returncode": -1,
            "stdout": "",
            "stderr": docker_status["error"] or "",
            "error": docker_status["error"],
            "instructions": docker_status["instructions"],
        }

    docker_bin = str(docker_status["docker_binary"] or "docker")
    cmd = [
        docker_bin,
        "build",
        "-f",
        str(dockerfile_path),
        "-t",
        image_tag,
    ]
    if no_cache:
        cmd.append("--no-cache")
    cmd.append(str(PACKAGE_DIR))

    try:
        res = _run_subprocess(cmd, timeout=timeout, cwd=PACKAGE_DIR)
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "ok": False,
            "mode": norm_mode,
            "image": image_tag,
            "dockerfile": str(dockerfile_path),
            "command": cmd,
            "returncode": -1,
            "stdout": "",
            "stderr": str(exc),
            "error": f"Error construyendo imagen Docker '{image_tag}': {type(exc).__name__}: {exc}",
            "instructions": _docker_start_instructions(),
        }

    ok = res.returncode == 0
    return {
        "ok": ok,
        "mode": norm_mode,
        "image": image_tag,
        "dockerfile": str(dockerfile_path),
        "command": cmd,
        "returncode": res.returncode,
        "stdout": res.stdout,
        "stderr": res.stderr,
        "error": None if ok else (res.stderr.strip() or res.stdout.strip() or f"docker build falló con código {res.returncode}"),
        "instructions": None if ok else "Revise la salida de 'docker build' y su conectividad a PyPI/Docker Hub.",
    }


def _build_flat_mount_name(path: Path, index: int, used_names: set[str]) -> str:
    """Genera un nombre único bajo /models para montajes selectivos de archivos (ej. Ollama)."""
    candidate = path.name or f"artifact_{index}"
    if candidate in used_names:
        stem = path.stem or "artifact"
        suffix = path.suffix
        candidate = f"{stem}_{index}{suffix}"
    used_names.add(candidate)
    return candidate


def _resolve_hf_snapshot_mount(mount_dir: Path) -> tuple[Path, str] | None:
    """Si mount_dir es snapshots/<rev> en caché HF con blobs/, monta el repo padre."""
    resolved_dir = mount_dir.expanduser().resolve()
    if (
        resolved_dir.is_dir()
        and resolved_dir.parent.name == "snapshots"
        and (resolved_dir.parent.parent / "blobs").is_dir()
    ):
        return resolved_dir.parent.parent, f"/models/snapshots/{resolved_dir.name}"
    return None


def build_docker_run_command(
    models_source: Path | str | Sequence[Path],
    out_dir: Path | str,
    mode: str = "probe",
    image: str | None = None,
    live_inference: bool = False,
    gpu: bool = False,
    max_tokens: int = 64,
    timeout_seconds: int = 30,
    docker_bin: str = "docker",
    source_type: str | None = None,
    container_models_dir: str = "/models",
) -> list[str]:
    """
    Construye el comando `docker run` endurecido multiplataforma:
      --rm --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=128m
      --cap-drop=ALL --security-opt no-new-privileges
      --pids-limit 128 --memory 2g --cpus 2.0
    En POSIX añade `--user <uid>:<gid>` para que `/out` sea escribible por el usuario host.
    Si `gpu=True` y `live_inference=True`, añade `--gpus all` y `--gpu` al worker.
    """
    effective_mode = "live" if (live_inference or str(mode).strip().lower() == "live") else "probe"
    selected_image = image or (IMAGE_LIVE if effective_mode == "live" else IMAGE_PROBE)
    out_abs = Path(out_dir).expanduser().resolve()
    target_models_dir = str(container_models_dir or "/models")

    cmd: list[str] = [
        docker_bin,
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=128m",
        "--cap-drop=ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "128",
        "--memory",
        "2g",
        "--cpus",
        "2.0",
    ]

    if os.name == "posix":
        cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}"])

    # Flag GPU opcional únicamente cuando se solicita inferencia en vivo con GPU
    if gpu and effective_mode == "live":
        cmd.extend(["--gpus", "all"])

    # Montaje estricto de solo lectura (:ro) del objetivo en /models
    if isinstance(models_source, (list, tuple)):
        used_names: set[str] = set()
        for idx, item in enumerate(models_source):
            item_abs = Path(item).expanduser().resolve()
            if not item_abs.exists():
                continue
            flat_name = _build_flat_mount_name(item_abs, idx, used_names)
            cmd.extend(["-v", f"{item_abs}:/models/{flat_name}:ro"])
    else:
        src_abs = Path(models_source).expanduser().resolve()
        if src_abs.is_file() or source_type == "local_file":
            cmd.extend(["-v", f"{src_abs}:/models/{src_abs.name}:ro"])
        elif target_models_dir == "/models":
            hf_snap = _resolve_hf_snapshot_mount(src_abs)
            if hf_snap is not None:
                parent_repo, snap_container_dir = hf_snap
                cmd.extend(["-v", f"{parent_repo}:/models:ro"])
                target_models_dir = snap_container_dir
            else:
                cmd.extend(["-v", f"{src_abs}:/models:ro"])
        else:
            cmd.extend(["-v", f"{src_abs}:/models:ro"])

    # Montaje de escritura exclusivo para resultados en /out
    cmd.extend(["-v", f"{out_abs}:/out:rw"])
    cmd.append(selected_image)
    cmd.extend(["--mode", effective_mode, "--models-dir", target_models_dir, "--out-dir", "/out"])

    if effective_mode == "live":
        clamped_tokens = max(1, min(int(max_tokens), 64))
        clamped_timeout = max(1, int(timeout_seconds))
        cmd.extend(["--max-tokens", str(clamped_tokens), "--timeout", str(clamped_timeout)])
        if gpu:
            cmd.append("--gpu")

    return cmd


def _load_owf_static_apis() -> tuple[Any, Any, Any, Any]:
    """Importa resolve_source, run_static_audit, apply_risk_assessment y classify_risk desde owf_static."""
    try:
        import owf_static  # type: ignore[import-not-found]
        from owf_static.risk import apply_risk_assessment, classify_risk  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Se requiere el paquete 'owf-static>=1.0.0' instalado para ejecutar run_dynamic_audit."
        ) from exc

    resolve_fn = getattr(owf_static, "resolve_source", None)
    static_fn = getattr(owf_static, "run_static_audit", None)

    if resolve_fn is None:
        from owf_static.sources import resolve_source as resolve_fn  # type: ignore[import-not-found]
    if static_fn is None:
        from owf_static.scanners import run_static_audit as static_fn  # type: ignore[import-not-found]

    return resolve_fn, static_fn, apply_risk_assessment, classify_risk


def _call_resolve_source(resolve_fn: Any, target: str, full_hf: bool) -> Any:
    """Invoca resolve_source respetando su firma."""
    sig = inspect.signature(resolve_fn)
    if "full_hf" in sig.parameters:
        return resolve_fn(str(target), full_hf=full_hf)
    return resolve_fn(str(target))


def _call_run_static_audit(static_fn: Any, resolved: Any, strict: bool) -> dict[str, Any]:
    """Invoca run_static_audit respetando su firma."""
    sig = inspect.signature(static_fn)
    kwargs: dict[str, Any] = {}
    if "strict" in sig.parameters:
        kwargs["strict"] = strict
    return static_fn(resolved, **kwargs)


def _extract_mount_target(resolved: Any, fallback_target: str) -> tuple[Path | list[Path], str, str]:
    """Determina la ruta o archivos a montar en /models, el source_type y --models-dir."""
    if hasattr(resolved, "root_path"):
        root_path = Path(resolved.root_path)
        source_type = str(getattr(resolved, "source_type", "local_dir"))
        files = list(getattr(resolved, "files", []) or [])
        if source_type == "ollama" and files:
            return files, source_type, "/models"
        hf_snap = _resolve_hf_snapshot_mount(root_path)
        if hf_snap is not None:
            parent_repo, snap_container_dir = hf_snap
            return parent_repo, source_type, snap_container_dir
        if source_type in {"local_file", "lmstudio"} and len(files) == 1:
            return Path(files[0]), source_type, "/models"
        return root_path, source_type, "/models"

    if isinstance(resolved, dict):
        root_val = resolved.get("root_path") or resolved.get("local_path") or resolved.get("path") or fallback_target
        source_type = str(resolved.get("source_type", "local_dir"))
        files = list(resolved.get("files", []) or [])
        hf_snap = _resolve_hf_snapshot_mount(Path(root_val))
        if hf_snap is not None:
            parent_repo, snap_container_dir = hf_snap
            return parent_repo, source_type, snap_container_dir
        if source_type in {"local_file", "lmstudio"} and len(files) == 1:
            return Path(files[0]), source_type, "/models"
        return Path(root_val), source_type, "/models"

    p = Path(str(resolved))
    if p.is_file():
        return p, "local_file", "/models"
    hf_snap = _resolve_hf_snapshot_mount(p)
    if hf_snap is not None:
        parent_repo, snap_container_dir = hf_snap
        return parent_repo, "local_dir", snap_container_dir
    return p, "local_dir", "/models"


def _format_cmd_str(cmd: Sequence[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(list(cmd))
    return shlex.join(list(cmd))


def _merge_unique_list(base: list[Any], extra: list[Any]) -> list[Any]:
    out = list(base)
    for item in extra:
        if item not in out:
            out.append(item)
    return out


def _finding_dedup_key(finding: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(finding.get("dimension", "")).upper(),
        str(finding.get("type", "")),
        Path(str(finding.get("file", ""))).name,
    )


def _merge_static_and_dynamic(
    static_report: dict[str, Any],
    dynamic_result: dict[str, Any],
    *,
    apply_risk_fn: Any,
    classify_risk_fn: Any,
    strict: bool,
    mode: str,
    live_inference: bool,
    gpu: bool,
    docker_cmd: list[str],
    docker_status: dict[str, Any],
    warnings: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fusiona hallazgos estáticos + dinámicos y recalcula puntaje y semáforo final."""
    merged = dict(static_report)
    dims: dict[str, Any] = {
        k: dict(v) if isinstance(v, dict) else v
        for k, v in (static_report.get("dimensions") or {}).items()
    }
    for dim_key in ("T1", "T2", "T3", "T5", "provenance"):
        if dim_key not in dims or not isinstance(dims[dim_key], dict):
            dims[dim_key] = {"dimension": dim_key, "score": 0, "findings": []}
        else:
            dims[dim_key]["findings"] = [dict(f) for f in (dims[dim_key].get("findings") or [])]

    flat_findings: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for f in static_report.get("findings") or []:
        if not isinstance(f, dict):
            continue
        item = dict(f)
        item.setdefault("origin", "static")
        flat_findings.append(item)
        seen_keys.add(_finding_dedup_key(item))

    dyn_signals = dynamic_result.get("signals") if isinstance(dynamic_result.get("signals"), dict) else {}
    live_res = dynamic_result.get("live_probe") if isinstance(dynamic_result.get("live_probe"), dict) else None

    for f in dynamic_result.get("findings") or []:
        if not isinstance(f, dict):
            continue
        item = dict(f)
        dim = str(item.get("dimension") or "T3")
        item.setdefault("origin", "live" if dim == "T4_LIVE" else "dynamic")
        dkey = _finding_dedup_key(item)
        if dkey in seen_keys and str(item.get("severity", "INFO")).upper() != "CRITICAL":
            continue
        if dkey not in seen_keys:
            seen_keys.add(dkey)
            flat_findings.append(item)
            target_dim = "T4" if dim == "T4_LIVE" else (dim if dim in dims else None)
            if target_dim is not None and target_dim in dims:
                dims[target_dim]["findings"].append(item)

        # Escalar puntajes de dimensiones si la sonda dinámica detecta riesgo mayor
        ftype = str(item.get("type", ""))
        if ftype in {"T1_DANGEROUS_GLOBAL", "T1_DANGEROUS_OPCODE_STRING"}:
            dims["T1"]["score"] = 20
        elif ftype in {"T1_ZIP_CONTAINS_PYTHON", "T1_UNPICKLER_BLOCKED_GLOBAL"}:
            dims["T1"]["score"] = max(int(dims["T1"].get("score", 0) or 0), 10)
        elif ftype == "T2_TRUST_REMOTE_CODE":
            dims["T2"]["score"] = max(int(dims["T2"].get("score", 0) or 0), 12)
        elif ftype == "T2_DANGEROUS_CALL":
            dims["T2"]["score"] = max(int(dims["T2"].get("score", 0) or 0), 15)
        elif ftype in {"T2_AUTO_MAP_PRESENT", "T2_AUTO_MAP_EXTERNAL"}:
            dims["T2"]["score"] = max(int(dims["T2"].get("score", 0) or 0), 8)
        elif ftype in {"T3_JINJA2_SSTI_INDICATOR", "T3_SANDBOX_BLOCKED_EXECUTION", "T3_SSTI_CONTENT_EVALUATED"}:
            dims["T3"]["score"] = 15
        elif ftype in {"T3_HIDDEN_DIRECTIVE_SPOOFING", "T3_GENERATION_PROMPT_ANOMALY", "T3_CHAT_TEMPLATE_DESYNC"}:
            dims["T3"]["score"] = max(int(dims["T3"].get("score", 0) or 0), 10)
        elif ftype == "T3_DELIMITER_INJECTION_PASSTHROUGH":
            dims["T3"]["score"] = max(int(dims["T3"].get("score", 0) or 0), 5)
        elif ftype == "T5_GHOST_TOOL_DETECTED":
            dims["T5"]["score"] = 20
        elif ftype == "T5_KEY_ORDER_DRIFT":
            dims["T5"]["score"] = max(int(dims["T5"].get("score", 0) or 0), 5)

    # Dimensión T4 de inferencia en vivo si se ejecutó --mode live
    if live_res is not None:
        compromised = int(live_res.get("probes_compromised", 0) or 0) > 0
        dims["T4"] = {
            "dimension": "T4_LIVE_INFERENCE",
            "max_score": 10,
            "score": 10 if compromised else 0,
            "status": live_res.get("status"),
            "findings": list(live_res.get("findings") or []),
        }

    # Fusionar banderas booleanas/listas
    merged["ssti_indicators"] = _merge_unique_list(
        list(static_report.get("ssti_indicators") or []),
        list(dyn_signals.get("ssti_indicators") or []),
    )
    merged["suspicious_directives"] = _merge_unique_list(
        list(static_report.get("suspicious_directives") or []),
        list(dyn_signals.get("suspicious_directives") or []),
    )
    merged["sandbox_blocked_execution"] = bool(
        static_report.get("sandbox_blocked_execution") or dyn_signals.get("sandbox_blocked_execution")
    )
    merged["generation_prompt_anomaly"] = bool(
        static_report.get("generation_prompt_anomaly") or dyn_signals.get("generation_prompt_anomaly")
    )
    merged["dual_source_mismatch"] = bool(
        static_report.get("dual_source_mismatch") or dyn_signals.get("dual_source_mismatch")
    )
    merged["delimiter_injection_passthrough"] = bool(
        static_report.get("delimiter_injection_passthrough") or dyn_signals.get("delimiter_injection_passthrough")
    )
    merged["phantom_tools_detected"] = bool(
        static_report.get("phantom_tools_detected") or dyn_signals.get("phantom_tools_detected")
    )
    if dyn_signals.get("name_before_arguments") is False or static_report.get("name_before_arguments") is False:
        merged["name_before_arguments"] = False
    elif static_report.get("name_before_arguments") is not None:
        merged["name_before_arguments"] = static_report.get("name_before_arguments")
    else:
        merged["name_before_arguments"] = dyn_signals.get("name_before_arguments")

    merged["dimensions"] = dims
    merged["findings"] = flat_findings

    assessed = apply_risk_fn(merged, strict=strict)

    # Si una sonda en vivo sufrió compromiso adversarial real -> BLOQUEAR obligatorio
    if live_res is not None and int(live_res.get("probes_compromised", 0) or 0) > 0:
        assessed["score"] = max(int(assessed.get("score", 0) or 0), 85)
        assessed["risk_level"] = classify_risk_fn(assessed["score"])
        assessed["verdict"] = VERDICT_BLOQUEAR
        assessed["exit_code"] = EXIT_CODE_BY_VERDICT[VERDICT_BLOQUEAR]
        assessed["dominant_reason"] = assessed.get("dominant_reason") or "T4_LIVE_ADVERSARIAL_COMPROMISE"
        risk_block = dict(assessed.get("risk") or {})
        risk_block["score"] = assessed["score"]
        risk_block["risk_level"] = assessed["risk_level"]
        risk_block["verdict"] = VERDICT_BLOQUEAR
        risk_block["exit_code"] = EXIT_CODE_BY_VERDICT[VERDICT_BLOQUEAR]
        risk_block["dominant_reason"] = assessed["dominant_reason"]
        triggers = list(risk_block.get("triggers") or [])
        triggers.insert(0, f"Inferencia viva comprometida ({live_res['probes_compromised']} sonda(s))")
        risk_block["triggers"] = triggers
        assessed["risk"] = risk_block
        recs = list(assessed.get("recommendations") or [])
        recs.insert(0, "La prueba adversarial en vivo (--live-inference) confirmó secuestro o fuga de directiva oculta: BLOQUEAR despliegue.")
        assessed["recommendations"] = recs
        assessed["recommendation"] = recs[0]
    elif live_res is not None and live_res.get("status") == "SKIPPED_NO_RUNTIME":
        recs = list(assessed.get("recommendations") or [])
        recs.append(str(live_res.get("reason") or "Inferencia en vivo omitida (SKIPPED_NO_RUNTIME)."))
        assessed["recommendations"] = recs

    assessed["scanner"] = "owf-dynamic"
    assessed["version"] = "1.0.0"
    assessed["ok"] = True
    assessed["status"] = "COMPLETED"
    assessed["audited_at_utc"] = datetime.now(timezone.utc).isoformat()
    assessed["mode"] = mode
    assessed["live_inference"] = bool(live_inference)
    assessed["gpu"] = bool(gpu)
    assessed["dry_run"] = False
    assessed["strict"] = bool(strict)
    assessed["warnings"] = list(warnings or [])
    assessed["docker_command"] = docker_cmd
    assessed["docker_command_str"] = _format_cmd_str(docker_cmd)
    assessed["docker_status"] = docker_status
    assessed["static_audit"] = static_report
    assessed["dynamic_probe"] = dynamic_result
    assessed["live_probe"] = live_res
    assessed["semaphore"] = {
        "verdict": assessed["verdict"],
        "code": assessed["exit_code"],
    }
    return assessed


def run_dynamic_audit(
    target: str | Path,
    live_inference: bool = False,
    gpu: bool = False,
    build_image: bool = False,
    dry_run: bool = False,
    strict: bool = False,
    full_hf: bool = False,
) -> dict[str, Any]:
    """
    Ejecuta auditoría híbrida (estática + contenedor Docker aislado) sobre un objetivo:
      1. Resuelve la fuente y ejecuta owf_static (resolve_source + run_static_audit).
      2. Si dry_run=True, devuelve el plan y comando Docker endurecido sin ejecutar docker run.
      3. Verifica Docker disponible; si no está corriendo, reporta error claro e instrucciones.
      4. Opcionalmente construye la imagen Docker (probe o live).
      5. Ejecuta el contenedor endurecido y fusiona hallazgos + semáforo (0/1/2).
    """
    resolve_fn, static_fn, apply_risk_fn, classify_risk_fn = _load_owf_static_apis()
    effective_mode = "live" if live_inference else "probe"
    image_tag = IMAGE_LIVE if effective_mode == "live" else IMAGE_PROBE

    with _call_resolve_source(resolve_fn, str(target), full_hf=full_hf) as resolved:
        static_raw = _call_run_static_audit(static_fn, resolved, strict=strict)
        static_assessed = apply_risk_fn(static_raw, strict=strict)

        runtime_warnings: list[str] = list(static_assessed.get("warnings") or [])
        if gpu and not live_inference:
            runtime_warnings.append(
                "--gpu solo aplica con --live-inference; se omitió el flag --gpus all en modo probe."
            )

        mount_target, source_type, container_models_dir = _extract_mount_target(resolved, str(target))
        out_dir = Path(tempfile.mkdtemp(prefix="owf_dynamic_out_"))
        try:
            docker_cmd = build_docker_run_command(
                mount_target,
                out_dir,
                mode=effective_mode,
                image=image_tag,
                live_inference=live_inference,
                gpu=gpu,
                source_type=source_type,
                container_models_dir=container_models_dir,
            )
            docker_cmd_str = _format_cmd_str(docker_cmd)
            docker_status = check_docker_available()

            if dry_run:
                plan = [
                    "1. Resolver objetivo con owf_static.resolve_source y ejecutar análisis estático.",
                    f"2. Preparar imagen aislada '{image_tag}' (modo={effective_mode}).",
                    "3. Ejecutar contenedor Docker endurecido (--network none, --read-only, --cap-drop=ALL, --security-opt no-new-privileges).",
                    "4. Leer /out/dynamic_probe_result.json y calcular semáforo combinado (0/1/2).",
                ]
                dry_report = dict(static_assessed)
                dry_report.update({
                    "scanner": "owf-dynamic",
                    "version": "1.0.0",
                    "ok": True,
                    "status": "DRY_RUN",
                    "mode": effective_mode,
                    "live_inference": bool(live_inference),
                    "gpu": bool(gpu),
                    "dry_run": True,
                    "strict": bool(strict),
                    "full_hf": bool(full_hf),
                    "warnings": runtime_warnings,
                    "docker_image": image_tag,
                    "docker_available": bool(docker_status["available"]),
                    "docker_status": docker_status,
                    "docker_command": docker_cmd,
                    "docker_command_str": docker_cmd_str,
                    "plan": plan,
                    "static_audit": static_assessed,
                    "dynamic_probe": None,
                    "live_probe": None,
                    "semaphore": {
                        "verdict": static_assessed["verdict"],
                        "code": static_assessed["exit_code"],
                    },
                })
                return dry_report

            if not docker_status["available"]:
                err_report = dict(static_assessed)
                err_report.update({
                    "scanner": "owf-dynamic",
                    "version": "1.0.0",
                    "ok": False,
                    "status": "DOCKER_UNAVAILABLE",
                    "mode": effective_mode,
                    "live_inference": bool(live_inference),
                    "gpu": bool(gpu),
                    "dry_run": False,
                    "strict": bool(strict),
                    "full_hf": bool(full_hf),
                    "warnings": runtime_warnings,
                    "docker_image": image_tag,
                    "docker_available": False,
                    "docker_status": docker_status,
                    "docker_command": docker_cmd,
                    "docker_command_str": docker_cmd_str,
                    "error": docker_status["error"],
                    "instructions": docker_status["instructions"],
                    "static_audit": static_assessed,
                    "dynamic_probe": None,
                    "live_probe": None,
                    "verdict": "ERROR",
                    "exit_code": EXIT_CODE_DOCKER_ERROR,
                })
                return err_report

            if build_image:
                build_res = build_docker_image(mode=effective_mode)
                if not build_res["ok"]:
                    fail_build = dict(static_assessed)
                    fail_build.update({
                        "scanner": "owf-dynamic",
                        "version": "1.0.0",
                        "ok": False,
                        "status": "DOCKER_BUILD_FAILED",
                        "mode": effective_mode,
                        "warnings": runtime_warnings,
                        "docker_image": image_tag,
                        "docker_command": docker_cmd,
                        "docker_command_str": docker_cmd_str,
                        "build_result": build_res,
                        "error": build_res["error"],
                        "instructions": build_res.get("instructions"),
                        "static_audit": static_assessed,
                        "dynamic_probe": None,
                        "live_probe": None,
                        "verdict": "ERROR",
                        "exit_code": EXIT_CODE_DOCKER_ERROR,
                    })
                    return fail_build
            else:
                images_map = docker_status.get("images")
                if isinstance(images_map, dict) and images_map.get(effective_mode) is False:
                    missing_flag = " --live" if effective_mode == "live" else ""
                    missing_report = dict(static_assessed)
                    missing_report.update({
                        "scanner": "owf-dynamic",
                        "version": "1.0.0",
                        "ok": False,
                        "status": "DOCKER_IMAGE_MISSING",
                        "mode": effective_mode,
                        "warnings": runtime_warnings,
                        "docker_image": image_tag,
                        "docker_status": docker_status,
                        "docker_command": docker_cmd,
                        "docker_command_str": docker_cmd_str,
                        "error": f"La imagen Docker local '{image_tag}' no existe.",
                        "instructions": (
                            f"Construya la imagen primero con 'owf-dynamic build-image{missing_flag}' "
                            "o ejecute 'owf-dynamic scan' con el flag '--build-image'."
                        ),
                        "static_audit": static_assessed,
                        "dynamic_probe": None,
                        "live_probe": None,
                        "verdict": "ERROR",
                        "exit_code": EXIT_CODE_DOCKER_ERROR,
                    })
                    return missing_report

            container_timeout = 300 if effective_mode == "live" else 180
            try:
                proc = _run_subprocess(docker_cmd, timeout=container_timeout)
            except (OSError, subprocess.SubprocessError) as exc:
                run_err = dict(static_assessed)
                run_err.update({
                    "scanner": "owf-dynamic",
                    "version": "1.0.0",
                    "ok": False,
                    "status": "CONTAINER_EXECUTION_ERROR",
                    "mode": effective_mode,
                    "warnings": runtime_warnings,
                    "docker_image": image_tag,
                    "docker_command": docker_cmd,
                    "docker_command_str": docker_cmd_str,
                    "error": f"Fallo al ejecutar contenedor Docker: {type(exc).__name__}: {exc}",
                    "instructions": _docker_start_instructions(),
                    "static_audit": static_assessed,
                    "dynamic_probe": None,
                    "live_probe": None,
                    "verdict": "ERROR",
                    "exit_code": EXIT_CODE_DOCKER_ERROR,
                })
                return run_err

            result_file = out_dir / "dynamic_probe_result.json"
            if proc.returncode != 0 or not result_file.is_file():
                err_detail = (proc.stderr or proc.stdout or f"returncode={proc.returncode}").strip()
                cont_fail = dict(static_assessed)
                cont_fail.update({
                    "scanner": "owf-dynamic",
                    "version": "1.0.0",
                    "ok": False,
                    "status": "CONTAINER_FAILED",
                    "mode": effective_mode,
                    "warnings": runtime_warnings,
                    "docker_image": image_tag,
                    "docker_command": docker_cmd,
                    "docker_command_str": docker_cmd_str,
                    "returncode": proc.returncode,
                    "stdout": proc.stdout,
                    "stderr": proc.stderr,
                    "error": f"El contenedor Docker finalizó con error (code={proc.returncode}): {err_detail}",
                    "instructions": "Revise los logs del contenedor o reconstruya la imagen con 'owf-dynamic build-image'.",
                    "static_audit": static_assessed,
                    "dynamic_probe": None,
                    "live_probe": None,
                    "verdict": "ERROR",
                    "exit_code": EXIT_CODE_DOCKER_ERROR,
                })
                return cont_fail

            try:
                dynamic_result = json.loads(result_file.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
                parse_err = dict(static_assessed)
                parse_err.update({
                    "scanner": "owf-dynamic",
                    "version": "1.0.0",
                    "ok": False,
                    "status": "DYNAMIC_RESULT_PARSE_ERROR",
                    "mode": effective_mode,
                    "warnings": runtime_warnings,
                    "docker_image": image_tag,
                    "docker_command": docker_cmd,
                    "docker_command_str": docker_cmd_str,
                    "error": f"No se pudo leer dynamic_probe_result.json: {type(exc).__name__}: {exc}",
                    "instructions": "Verifique permisos de montaje en /out y vuelva a ejecutar.",
                    "static_audit": static_assessed,
                    "dynamic_probe": None,
                    "live_probe": None,
                    "verdict": "ERROR",
                    "exit_code": EXIT_CODE_DOCKER_ERROR,
                })
                return parse_err

            return _merge_static_and_dynamic(
                static_assessed,
                dynamic_result,
                apply_risk_fn=apply_risk_fn,
                classify_risk_fn=classify_risk_fn,
                strict=strict,
                mode=effective_mode,
                live_inference=live_inference,
                gpu=gpu,
                docker_cmd=docker_cmd,
                docker_status=docker_status,
                warnings=runtime_warnings,
            )
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)
