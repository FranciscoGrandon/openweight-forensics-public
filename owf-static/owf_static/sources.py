#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Creado por Francisco Grandón Vergara
"""
Resolución y descubrimiento de fuentes de modelos Open-Weight para owf-static.
Soporta rutas locales, modelos locales de Ollama, LM Studio, caché de Hugging Face
y descarga selectiva de metadatos remotos desde Hugging Face Hub sin bajar pesos multi-GB.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


HF_METADATA_ALLOW_PATTERNS: list[str] = [
    "*.json",
    "*.jinja",
    "*.j2",
    "*.py",
    "*.txt",
    "*.md",
]

PICKLE_ARTIFACT_EXTENSIONS: tuple[str, ...] = (
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
    ".ckpt",
)

MAX_HF_SMALL_PICKLE_BYTES: int = 50 * 1024 * 1024  # 50 MiB
MAX_JSON_DEPTH: int = 512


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


MODEL_ARTIFACT_EXTENSIONS: set[str] = {
    ".gguf",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
    ".ckpt",
    ".jinja",
    ".j2",
}

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


@dataclass
class ResolvedSource:
    """Representa una fuente de modelo resuelta y lista para inspección estática."""

    target: str
    source_type: str
    label: str
    root_path: Path
    files: list[Path] = field(default_factory=list)
    cleanup_dir: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __enter__(self) -> ResolvedSource:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Elimina directorios temporales creados durante descargas remotas."""
        if self.cleanup_dir is None:
            return
        tmp_path = self.cleanup_dir
        self.cleanup_dir = None
        if not tmp_path.exists():
            return
        try:
            shutil.rmtree(tmp_path)
        except OSError as exc:
            warnings = self.metadata.setdefault("cleanup_warnings", [])
            if isinstance(warnings, list):
                warnings.append(f"No se pudo limpiar temporal {tmp_path}: {exc}")
            print(f"[owf-static] Aviso limpiando temporal {tmp_path}: {exc}", file=sys.stderr)


def _collect_directory_files(directory: Path, warnings: list[str] | None = None) -> list[Path]:
    """Recorre un directorio determinísticamente omitiendo .cache, .git, .lock y symlinks externos."""
    root_resolved = directory.resolve()
    collected: list[Path] = []
    for root, dirs, filenames in os.walk(root_resolved):
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            if d == ".cache" or d.startswith(".git"):
                continue
            dir_candidate = Path(root) / d
            if dir_candidate.is_symlink():
                try:
                    dir_resolved = dir_candidate.resolve()
                    if not dir_resolved.is_relative_to(root_resolved):
                        if warnings is not None:
                            warnings.append(
                                f"Directorio symlink omitido fuera de root_path: {dir_candidate} -> {dir_resolved}"
                            )
                        continue
                except OSError as exc:
                    if warnings is not None:
                        warnings.append(f"No se pudo resolver symlink de directorio {dir_candidate}: {exc}")
                    continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fname in sorted(filenames):
            if fname.lower().endswith(".lock"):
                continue
            candidate = Path(root) / fname
            try:
                resolved = candidate.resolve()
            except OSError as exc:
                if warnings is not None:
                    warnings.append(f"No se pudo resolver archivo {candidate}: {exc}")
                continue
            if not resolved.is_relative_to(root_resolved):
                if warnings is not None:
                    warnings.append(
                        f"Symlink omitido fuera de root_path: {candidate} -> {resolved}"
                    )
                continue
            collected.append(resolved)
    return sorted(set(collected))


def _ollama_model_roots() -> list[Path]:
    """Obtiene las rutas candidatas de almacenamiento de modelos Ollama."""
    roots: list[Path] = []
    env_models = os.environ.get("OLLAMA_MODELS", "").strip()
    if env_models:
        env_path = Path(env_models).expanduser()
        roots.append(env_path)
        if env_path.name.lower() != "models" and (env_path / "models").is_dir():
            roots.append(env_path / "models")
    default_root = Path.home() / ".ollama" / "models"
    if default_root not in roots:
        roots.append(default_root)
    return [r for r in roots if r.exists()]


def _lmstudio_model_roots() -> list[Path]:
    """Obtiene las rutas candidatas de modelos locales de LM Studio."""
    candidates: list[Path] = []
    env_dir = os.environ.get("LMSTUDIO_MODELS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend([
        Path.home() / ".lmstudio" / "models",
        Path.home() / ".cache" / "lm-studio" / "models",
    ])
    unique: list[Path] = []
    for item in candidates:
        resolved = item.resolve() if item.exists() else item
        if resolved.exists() and resolved not in unique:
            unique.append(resolved)
    return unique


def _hf_cache_hub_roots() -> list[Path]:
    """Obtiene las rutas de caché local de Hugging Face Hub."""
    candidates: list[Path] = []
    hf_hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hf_hub_cache:
        candidates.append(Path(hf_hub_cache).expanduser())
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        candidates.append(Path(hf_home).expanduser() / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    unique: list[Path] = []
    for item in candidates:
        if item.exists() and item not in unique:
            unique.append(item)
    return unique


def _is_under_any_root(path: Path, roots: list[Path]) -> bool:
    """Verifica si una ruta reside dentro de alguno de los directorios raíz dados."""
    resolved = path.resolve()
    for root in roots:
        try:
            resolved.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def _parse_ollama_spec(raw_spec: str) -> tuple[str, str]:
    """Separa referencia Ollama en (repo_path, tag) con 'latest' por defecto."""
    spec = raw_spec.strip()
    if spec.lower().startswith("ollama:"):
        spec = spec[len("ollama:"):].strip()
    spec = spec.strip("/")
    last_segment = spec.rsplit("/", 1)[-1]
    if ":" in last_segment:
        repo_part, tag = spec.rsplit(":", 1)
    else:
        repo_part, tag = spec, "latest"
    return repo_part.strip("/"), (tag.strip() or "latest")


def _candidate_ollama_manifest_paths(ollama_root: Path, repo_part: str, tag: str) -> list[Path]:
    """Construye rutas posibles en manifests/ y manifests-v2/ para un modelo Ollama."""
    parts = [p for p in repo_part.split("/") if p]
    candidates: list[Path] = []
    if len(parts) == 1:
        model = parts[0]
        candidates.extend([
            ollama_root / "manifests" / "registry.ollama.ai" / "library" / model / tag,
            ollama_root / "manifests-v2" / "ollama.com" / "library" / model / tag,
        ])
    elif len(parts) == 2:
        ns, model = parts
        candidates.extend([
            ollama_root / "manifests" / "registry.ollama.ai" / ns / model / tag,
            ollama_root / "manifests-v2" / "ollama.com" / ns / model / tag,
        ])
    elif len(parts) >= 3:
        candidates.extend([
            ollama_root / "manifests" / Path(*parts) / tag,
            ollama_root / "manifests-v2" / Path(*parts) / tag,
        ])
    return candidates


def _digest_to_blob_name(digest: str) -> str:
    return digest.strip().replace(":", "-")


def _collect_ollama_blobs_from_manifest(
    ollama_root: Path,
    manifest_path: Path,
    files_out: set[Path],
    missing_blobs: list[str],
    declared_size: list[int],
) -> None:
    """Resuelve los blobs y metadatos referenciados por un manifest Ollama (v1/v2/list)."""
    files_out.add(manifest_path.resolve())
    try:
        data = _safe_json_loads(manifest_path.read_text(encoding="utf-8"), max_depth=MAX_JSON_DEPTH)
    except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError, RecursionError):
        return
    if not isinstance(data, dict):
        return

    blobs_dir = ollama_root / "blobs"
    meta_dir = ollama_root / "metadata"

    def _add_digest(digest: str, required: bool = True, size_hint: int = 0) -> Path | None:
        if not digest:
            return None
        bname = _digest_to_blob_name(digest)
        bpath = blobs_dir / bname
        if bpath.is_file():
            files_out.add(bpath.resolve())
            declared_size[0] += size_hint if size_hint > 0 else bpath.stat().st_size
            meta_json = meta_dir / f"{bname}.json"
            if meta_json.is_file():
                files_out.add(meta_json.resolve())
            return bpath.resolve()
        if required:
            missing_blobs.append(digest)
        return None

    # Caso OCI manifest list v2 (multi-runner)
    manifests_list = data.get("manifests")
    if isinstance(manifests_list, list):
        resolved_sub = 0
        for entry in manifests_list:
            if not isinstance(entry, dict):
                continue
            dig = str(entry.get("digest") or "")
            if not dig:
                continue
            sub_blob = _add_digest(dig, required=False)
            if sub_blob is not None:
                resolved_sub += 1
                _collect_ollama_blobs_from_manifest(
                    ollama_root, sub_blob, files_out, missing_blobs, declared_size
                )
        if resolved_sub == 0 and manifests_list:
            first_dig = str(manifests_list[0].get("digest") or "") if isinstance(manifests_list[0], dict) else ""
            if first_dig:
                missing_blobs.append(first_dig)
        return

    cfg = data.get("config")
    if isinstance(cfg, dict) and isinstance(cfg.get("digest"), str):
        _add_digest(cfg["digest"], required=True, size_hint=int(cfg.get("size") or 0))

    layers = data.get("layers")
    if isinstance(layers, list):
        for layer in layers:
            if not isinstance(layer, dict):
                continue
            dig = layer.get("digest")
            if isinstance(dig, str):
                _add_digest(dig, required=True, size_hint=int(layer.get("size") or 0))


def _resolve_ollama_source(target: str) -> ResolvedSource | None:
    """Intenta resolver un objetivo Ollama desde OLLAMA_MODELS o ~/.ollama/models."""
    roots = _ollama_model_roots()
    if not roots:
        return None

    repo_part, tag = _parse_ollama_spec(target)
    if not repo_part:
        return None

    matched_root: Path | None = None
    manifest_paths: list[Path] = []
    for root in roots:
        found_here = [
            cand for cand in _candidate_ollama_manifest_paths(root, repo_part, tag)
            if cand.is_file()
        ]
        if found_here:
            matched_root = root
            manifest_paths = found_here
            break

    if matched_root is None or not manifest_paths:
        return None

    resolved_files: set[Path] = set()
    missing_blobs: list[str] = []
    declared_size = [0]
    for mpath in manifest_paths:
        _collect_ollama_blobs_from_manifest(
            matched_root, mpath, resolved_files, missing_blobs, declared_size
        )

    display_name = f"{repo_part}:{tag}"
    return ResolvedSource(
        target=target,
        source_type="ollama",
        label=f"{display_name} (Ollama)",
        root_path=matched_root.resolve(),
        files=sorted(resolved_files),
        metadata={
            "ollama_root": str(matched_root.resolve()),
            "model_ref": display_name,
            "manifest_paths": [str(p.resolve()) for p in manifest_paths],
            "missing_blobs": sorted(set(missing_blobs)),
            "declared_size_bytes": declared_size[0],
        },
    )


def _resolve_lmstudio_source(target: str) -> ResolvedSource:
    """Resuelve un modelo local en LM Studio por prefijo lmstudio: o ruta."""
    roots = _lmstudio_model_roots()
    if not roots:
        raise FileNotFoundError(
            "No se encontraron directorios de LM Studio (~/.lmstudio/models o ~/.cache/lm-studio/models)."
        )

    sub = target[len("lmstudio:"):].strip().lstrip("/\\")
    if not sub:
        raise ValueError("Especifica un nombre o ruta relativa tras 'lmstudio:'.")

    sub_norm = sub.replace("\\", "/").lower()
    matched_path: Path | None = None

    for root in roots:
        direct = root / sub
        if direct.exists():
            matched_path = direct.resolve()
            break

    if matched_path is None:
        candidates: list[Path] = []
        for root in roots:
            for item in root.rglob("*"):
                if ".cache" in item.parts:
                    continue
                try:
                    rel = item.relative_to(root).as_posix().lower()
                except ValueError:
                    continue
                if rel == sub_norm or item.name.lower() == sub_norm or sub_norm in rel:
                    candidates.append(item.resolve())
        dirs = sorted((c for c in candidates if c.is_dir()), key=lambda p: len(p.parts))
        files = sorted((c for c in candidates if c.is_file()), key=lambda p: len(p.parts))
        if dirs:
            matched_path = dirs[0]
        elif files:
            matched_path = files[0]

    if matched_path is None:
        raise FileNotFoundError(f"Modelo de LM Studio no encontrado para '{target}'.")

    warnings: list[str] = []
    files = [matched_path] if matched_path.is_file() else _collect_directory_files(matched_path, warnings=warnings)
    return ResolvedSource(
        target=target,
        source_type="lmstudio",
        label=f"{matched_path.name} (LM Studio)",
        root_path=matched_path if matched_path.is_dir() else matched_path.parent,
        files=files,
        metadata={"lmstudio_path": str(matched_path), "warnings": warnings},
    )


def _looks_like_explicit_local_path(target: str) -> bool:
    """Detecta rutas locales explícitas (./, .\\, ../, ..\\, /, ~/, unidad Windows)."""
    return (
        target.startswith(("./", ".\\", "../", "..\\", "/", "\\", "~/", "~\\"))
        or target in {".", "..", "~"}
        or bool(_WINDOWS_DRIVE_RE.match(target))
        or (len(target) == 2 and target[0].isalpha() and target[1] == ":")
    )


def _parse_hf_target(target: str) -> tuple[str, str | None] | None:
    """Extrae (repo_id, revision) desde hf:org/repo, URL huggingface.co u org/repo."""
    stripped = target.strip()
    if stripped.lower().startswith("hf:"):
        rest = stripped[3:].strip().strip("/")
        if "@" in rest:
            repo_id, rev = rest.split("@", 1)
            return repo_id.strip(), (rev.strip() or None)
        return rest, None

    if stripped.lower().startswith(("https://huggingface.co/", "http://huggingface.co/")):
        parsed = urlparse(stripped)
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"URL de Hugging Face inválida (falta org/repo): {target}")
        if parts[0] in {"datasets", "spaces"} and len(parts) >= 3:
            raise ValueError(f"Tipo de repositorio no soportado para auditoría de modelos: {parts[0]}")
        repo_id = f"{parts[0]}/{parts[1]}"
        revision: str | None = None
        if len(parts) >= 4 and parts[2] in {"tree", "blob", "resolve"}:
            revision = parts[3]
        return repo_id, revision

    if _looks_like_explicit_local_path(stripped):
        return None

    if _HF_REPO_RE.match(stripped) and ":" not in stripped:
        return stripped, None

    return None


def _extract_hf_entry_size(entry: Any) -> int | None:
    if isinstance(entry, dict):
        sz = entry.get("size")
        if isinstance(sz, int) and not isinstance(sz, bool):
            return sz
        lfs = entry.get("lfs")
        if isinstance(lfs, dict):
            lsz = lfs.get("size")
            if isinstance(lsz, int) and not isinstance(lsz, bool):
                return lsz
        return None

    sz = getattr(entry, "size", None)
    if isinstance(sz, int) and not isinstance(sz, bool):
        return sz
    lfs = getattr(entry, "lfs", None)
    if isinstance(lfs, dict):
        lsz = lfs.get("size")
        if isinstance(lsz, int) and not isinstance(lsz, bool):
            return lsz
    elif lfs is not None:
        lsz = getattr(lfs, "size", None)
        if isinstance(lsz, int) and not isinstance(lsz, bool):
            return lsz
    return None


def _normalize_hf_entries(entries: list[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in entries:
        if type(entry).__name__ == "RepoFolder":
            continue
        if isinstance(entry, dict):
            if entry.get("type") == "directory":
                continue
            path_val = entry.get("path") or entry.get("rfilename")
        else:
            if type(entry).__name__ != "MagicMock" and hasattr(entry, "tree_id"):
                continue
            path_val = getattr(entry, "path", None)
            if not isinstance(path_val, str):
                path_val = getattr(entry, "rfilename", None)
        if not isinstance(path_val, str):
            continue
        clean_path = path_val.strip().lstrip("/")
        if not clean_path or clean_path in seen:
            continue
        seen.add(clean_path)
        result.append({
            "path": clean_path,
            "size": _extract_hf_entry_size(entry),
        })
    return sorted(result, key=lambda item: item["path"])


def _extract_hf_remote_files(
    api: Any,
    repo_id: str,
    revision: str | None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Consulta list_repo_tree con fallback a model_info(..., files_metadata=True).siblings."""
    entries_raw: list[Any] = []
    tree_ok = False
    tree_err: str | None = None

    if hasattr(api, "list_repo_tree"):
        try:
            tree_iter = api.list_repo_tree(repo_id, revision=revision, recursive=True)
            entries_raw = list(tree_iter)
            tree_ok = True
        except Exception as exc:
            tree_err = f"list_repo_tree: {type(exc).__name__}: {exc}"

    remote_files = _normalize_hf_entries(entries_raw)
    if (not tree_ok or not remote_files) and hasattr(api, "model_info"):
        try:
            try:
                info = api.model_info(repo_id, revision=revision, files_metadata=True)
            except TypeError:
                info = api.model_info(repo_id, revision=revision)
            siblings = getattr(info, "siblings", None)
            if siblings is not None:
                fallback_files = _normalize_hf_entries(list(siblings))
                if fallback_files:
                    remote_files = fallback_files
                    tree_err = None
        except Exception as exc:
            if not tree_ok:
                tree_err = f"{tree_err or ''}; model_info: {type(exc).__name__}: {exc}".strip("; ")

    return remote_files, tree_err


def _resolve_hf_source(target: str, repo_id: str, revision: str | None, full_hf: bool) -> ResolvedSource:
    """Descarga selectivamente artefactos del repositorio HF en un directorio temporal."""
    try:
        import huggingface_hub
        snapshot_download = getattr(huggingface_hub, "snapshot_download", None)
        hf_api_cls = getattr(huggingface_hub, "HfApi", None)
        if snapshot_download is None:
            raise ImportError("snapshot_download no disponible en huggingface_hub")
    except ImportError as exc:
        raise RuntimeError(
            "El paquete 'huggingface_hub' es necesario para resolver repositorios de Hugging Face."
        ) from exc

    warnings: list[str] = []
    remote_files: list[dict[str, Any]] = []
    if not full_hf and hf_api_cls is not None:
        try:
            api = hf_api_cls()
            remote_files, tree_warning = _extract_hf_remote_files(api, repo_id, revision)
            if tree_warning:
                warnings.append(f"No se pudo listar árbol remoto completo de HF ({tree_warning})")
        except Exception as exc:
            warnings.append(f"No se pudo consultar árbol remoto de HF ({type(exc).__name__}): {exc}")

    remote_pickle_files = [
        rf for rf in remote_files
        if Path(rf["path"]).suffix.lower() in PICKLE_ARTIFACT_EXTENSIONS
    ]
    small_pickle_paths = [
        rf["path"]
        for rf in remote_pickle_files
        if rf["size"] is not None and 0 <= rf["size"] <= MAX_HF_SMALL_PICKLE_BYTES
    ]

    tmp_dir = Path(tempfile.mkdtemp(prefix="owf_static_hf_"))
    allow_patterns: list[str] | None = (
        None if full_hf else (list(HF_METADATA_ALLOW_PATTERNS) + small_pickle_paths)
    )

    try:
        downloaded = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(tmp_dir),
            allow_patterns=allow_patterns,
        )
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    root_path = Path(str(downloaded)).resolve()
    files = _collect_directory_files(root_path, warnings=warnings)
    downloaded_rel_paths = {
        p.relative_to(root_path).as_posix()
        for p in files
    }
    unscanned_remote_pickles: list[dict[str, Any]] = []
    if not full_hf:
        for rf in remote_pickle_files:
            if rf["path"] not in downloaded_rel_paths:
                reason = (
                    "size_unknown"
                    if rf["size"] is None
                    else ("exceeds_50mb_limit" if rf["size"] > MAX_HF_SMALL_PICKLE_BYTES else "not_downloaded")
                )
                unscanned_remote_pickles.append({
                    "path": rf["path"],
                    "size": rf["size"],
                    "reason": reason,
                })

    return ResolvedSource(
        target=target,
        source_type="huggingface",
        label=repo_id if revision is None else f"{repo_id}@{revision}",
        root_path=root_path,
        files=files,
        cleanup_dir=tmp_dir,
        metadata={
            "repo_id": repo_id,
            "revision": revision,
            "full_hf": full_hf,
            "allow_patterns": allow_patterns,
            "remote_files": remote_files,
            "remote_pickle_files": remote_pickle_files,
            "unscanned_remote_pickles": unscanned_remote_pickles,
            "warnings": warnings,
        },
    )


def resolve_source(target: str, full_hf: bool = False) -> ResolvedSource:
    """
    Resuelve un objetivo de auditoría (ruta local, Ollama, LM Studio o Hugging Face)
    sin copiar archivos multi-GB ni descargar pesos innecesarios por defecto.
    """
    raw_target = str(target).strip()
    if not raw_target:
        raise ValueError("El parámetro 'target' no puede estar vacío.")

    lower_target = raw_target.lower()

    # 1. Prefijo explícito Ollama
    if lower_target.startswith("ollama:"):
        ollama_res = _resolve_ollama_source(raw_target)
        if ollama_res is None:
            raise FileNotFoundError(f"No se encontró el manifest local de Ollama para '{raw_target}'.")
        return ollama_res

    # 2. Prefijo explícito LM Studio
    if lower_target.startswith("lmstudio:"):
        return _resolve_lmstudio_source(raw_target)

    # 3. Ruta local existente (archivo o directorio, incluyendo carpetas de LM Studio)
    local_candidate = Path(raw_target).expanduser()
    if local_candidate.exists():
        resolved_path = local_candidate.resolve()
        lm_roots = _lmstudio_model_roots()
        is_lmstudio = _is_under_any_root(resolved_path, lm_roots)
        if resolved_path.is_file():
            src_type = "lmstudio" if is_lmstudio else "local_file"
            return ResolvedSource(
                target=raw_target,
                source_type=src_type,
                label=resolved_path.name,
                root_path=resolved_path.parent,
                files=[resolved_path],
                metadata={"resolved_path": str(resolved_path)},
            )
        src_type = "lmstudio" if is_lmstudio else "local_dir"
        dir_warnings: list[str] = []
        dir_files = _collect_directory_files(resolved_path, warnings=dir_warnings)
        return ResolvedSource(
            target=raw_target,
            source_type=src_type,
            label=f"{resolved_path.name} (LM Studio)" if is_lmstudio else resolved_path.name,
            root_path=resolved_path,
            files=dir_files,
            metadata={"resolved_path": str(resolved_path), "warnings": dir_warnings},
        )

    if _looks_like_explicit_local_path(raw_target):
        raise FileNotFoundError(f"Ruta local no encontrada: '{raw_target}'")

    # 4. Autodetección Ollama sin prefijo cuando existe manifest en ~/.ollama/models (ej. gemma4:e4b)
    if not lower_target.startswith(("hf:", "https://", "http://")):
        ollama_auto = _resolve_ollama_source(raw_target)
        if ollama_auto is not None:
            return ollama_auto

    # 5. Hugging Face (hf:, URL o org/repo)
    hf_parsed = _parse_hf_target(raw_target)
    if hf_parsed is not None:
        repo_id, revision = hf_parsed
        return _resolve_hf_source(raw_target, repo_id, revision, full_hf=full_hf)

    raise FileNotFoundError(f"No se pudo resolver el objetivo '{raw_target}' localmente ni como repositorio válido.")


def _discover_ollama_models() -> list[dict[str, Any]]:
    """Descubre modelos registrados en manifests/ y manifests-v2/ de Ollama."""
    discovered: dict[str, dict[str, Any]] = {}
    for root in _ollama_model_roots():
        scan_bases = [
            (root / "manifests", "manifests"),
            (root / "manifests-v2", "manifests-v2"),
        ]
        for base_dir, kind in scan_bases:
            if not base_dir.is_dir():
                continue
            for mfile in sorted(base_dir.rglob("*")):
                if not mfile.is_file():
                    continue
                rel_parts = mfile.relative_to(base_dir).parts
                if len(rel_parts) < 3:
                    continue
                tag = rel_parts[-1]
                model_parts = rel_parts[:-1]
                if len(model_parts) >= 3 and model_parts[0] in {"registry.ollama.ai", "ollama.com"} and model_parts[1] == "library":
                    model_name = "/".join(model_parts[2:])
                elif len(model_parts) >= 2 and model_parts[0] in {"registry.ollama.ai", "ollama.com"}:
                    model_name = "/".join(model_parts[1:])
                else:
                    model_name = "/".join(model_parts)
                ref = f"{model_name}:{tag}"
                files_set: set[Path] = set()
                missing: list[str] = []
                size_acc = [0]
                _collect_ollama_blobs_from_manifest(root, mfile, files_set, missing, size_acc)

                if ref not in discovered:
                    discovered[ref] = {
                        "provider": "ollama",
                        "name": ref,
                        "target": f"ollama:{ref}",
                        "path": str(mfile.resolve()),
                        "manifest_kind": kind,
                        "files_count": len(files_set),
                        "size_bytes": size_acc[0],
                        "missing_blobs": len(set(missing)),
                    }
    return [discovered[k] for k in sorted(discovered)]


def _discover_lmstudio_models() -> list[dict[str, Any]]:
    """Descubre directorios de modelos locales en rutas de LM Studio."""
    discovered: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()
    for root in _lmstudio_model_roots():
        for current_root, dirs, filenames in os.walk(root):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            cur_path = Path(current_root).resolve()
            if cur_path == root.resolve():
                continue
            model_files = [
                cur_path / fn for fn in sorted(filenames)
                if Path(fn).suffix.lower() in MODEL_ARTIFACT_EXTENSIONS or fn.lower() == "config.json"
            ]
            if model_files and cur_path not in seen_dirs:
                seen_dirs.add(cur_path)
                total_size = 0
                for mf in model_files:
                    try:
                        total_size += mf.stat().st_size
                    except OSError:
                        continue
                rel_name = cur_path.relative_to(root.resolve()).as_posix()
                discovered.append({
                    "provider": "lmstudio",
                    "name": rel_name,
                    "target": f"lmstudio:{rel_name}",
                    "path": str(cur_path),
                    "files_count": len(model_files),
                    "size_bytes": total_size,
                })
                # Evitar descender dentro de subdirectorios de un mismo modelo ya capturado
                dirs[:] = []
    return sorted(discovered, key=lambda item: item["name"].lower())


def _discover_hf_cache_models() -> list[dict[str, Any]]:
    """Descubre modelos almacenados en el caché local de Hugging Face Hub."""
    discovered: list[dict[str, Any]] = []
    seen_repos: set[Path] = set()
    for hub_dir in _hf_cache_hub_roots():
        for entry in sorted(hub_dir.iterdir()):
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            resolved_entry = entry.resolve()
            if resolved_entry in seen_repos:
                continue
            seen_repos.add(resolved_entry)

            raw_repo = entry.name[len("models--"):]
            repo_id = raw_repo.replace("--", "/", 1) if "--" in raw_repo else raw_repo

            snap_target: Path = resolved_entry
            snapshots_dir = resolved_entry / "snapshots"
            ref_main = resolved_entry / "refs" / "main"
            if ref_main.is_file():
                try:
                    rev = ref_main.read_text(encoding="utf-8").strip()
                    candidate_snap = snapshots_dir / rev
                    if candidate_snap.is_dir():
                        snap_target = candidate_snap
                except OSError:
                    snap_target = resolved_entry
            elif snapshots_dir.is_dir():
                snaps = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
                if snaps:
                    snap_target = snaps[-1]

            files_count = 0
            total_size = 0
            for sub_root, sub_dirs, sub_files in os.walk(snap_target):
                sub_dirs[:] = [d for d in sub_dirs if d != ".cache"]
                for fn in sub_files:
                    if fn.endswith(".lock"):
                        continue
                    fp = Path(sub_root) / fn
                    files_count += 1
                    try:
                        total_size += fp.stat().st_size
                    except OSError:
                        continue

            discovered.append({
                "provider": "huggingface_cache",
                "name": repo_id,
                "target": str(snap_target),
                "path": str(resolved_entry),
                "files_count": files_count,
                "size_bytes": total_size,
            })
    return sorted(discovered, key=lambda item: item["name"].lower())


def discover_local_models() -> list[dict[str, Any]]:
    """
    Descubre modelos instalados localmente en Hugging Face cache, Ollama y LM Studio.
    Retorna una lista estructurada de diccionarios listos para auditoría.
    """
    results: list[dict[str, Any]] = []
    results.extend(_discover_ollama_models())
    results.extend(_discover_lmstudio_models())
    results.extend(_discover_hf_cache_models())
    return results
