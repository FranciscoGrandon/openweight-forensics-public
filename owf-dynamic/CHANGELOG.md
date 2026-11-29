# Creado por Francisco Grandón Vergara

# Registro de Cambios — owf-dynamic

Todos los cambios notables de este paquete se documentan en este archivo siguiendo el formato [Keep a Changelog](https://keepachangelog.com/es-ES/1.0.0/).

## [Unreleased]

### Corregido
- Guardrail determinista O(N) `MAX_JSON_DEPTH = 512` (`_safe_json_loads`) en `owf_dynamic/worker.py` (`_read_safetensors_header_only`, `_collect_template_sources`, `probe_config`, `probe_templates`), ignorando llaves/corchetes dentro de strings JSON con escape `\"` y convirtiendo `RecursionError` en `ValueError` consistente en todas las plataformas, junto a manejo seguro en `owf_dynamic/docker_runner.py` y cobertura unitaria con `mock.patch("json.loads")`.
- Endurecimiento de `owf_dynamic/worker.py`: tope `MAX_GGUF_ARRAY_DEPTH = 16`, validación `f.tell() <= file_size` tras `f.seek(..., io.SEEK_CUR)` en GGUF, captura de `RecursionError` y errores de lectura en `gguf.GGUFReader` y `.safetensors`, importación y captura explícita de `zlib.error` en ZIP PyTorch (`_safe_is_zipfile`), captura de `(OverflowError, MemoryError, RecursionError)` en `SafeUnpickler`, detección segura de `.bin` no-pickle (GGUF, GGML, Safetensors y streams sin opcodes), tope `MAX_TEXT_READ_BYTES` (20 MiB) y `RecursionError` en `probe_config` / `_analyze_python_ast`, análisis de Go templates Ollama sin extensión y soporte multilínea con llaves anidadas en `_inspect_tool_ordering`.
- Permisos y montajes en `owf_dynamic/docker_runner.py` y Dockerfiles: `--user <uid>:<gid>` en POSIX para escritura en `/out`, `chmod -R a+rX /app`, montaje del repositorio padre en snapshots HF (`snapshots/<rev>`) para preservar symlinks hacia `blobs/`, y montaje de archivo único cuando `source_type == "lmstudio"` tiene 1 archivo.
- Soporte real end-to-end de `--gpu` (`live_probe.py`, `worker.py`, `docker_runner.py`) pasando `n_gpu_layers=-1` y `--gpu` al worker en `--mode live`, más aviso explícito en `warnings` cuando se usa `--gpu` sin `--live-inference`.
- Compatibilidad de `--json` en consolas no-UTF-8 como Windows `cp1252` usando `ensure_ascii=True` en `owf_dynamic/cli.py`.
- Limpieza de dependencias no utilizadas en `Dockerfile.probe` (`jinja2 gguf`) y `Dockerfile.live` (`jinja2 gguf llama-cpp-python huggingface_hub`), y alineación de licencia en `owf-dynamic/pyproject.toml` a `license = "Apache-2.0"` (removiendo el clasificador `License ::` incompatible con PEP 639 en `setuptools >= 77`).

## [1.0.0] - 2026-11-29

### Añadido
- Estructura inicial del paquete Python `owf-dynamic` (`pyproject.toml`, `owf_dynamic/__init__.py`) complementario a `owf-static>=1.0.0`.
- Imágenes Docker endurecidas multiplataforma en `owf_dynamic/docker/Dockerfile.probe` y `owf_dynamic/docker/Dockerfile.live` basadas en `python:3.12-slim` con usuario no-root `owfuser` (UID 1000).
- Worker autónomo `owf_dynamic/worker.py` (`--mode probe` y `--mode live`) con `SafeUnpickler`, `pickletools.genops` (incluyendo ZIP PyTorch), `ImmutableSandboxedEnvironment` para plantillas Jinja2/GGUF/tokenizer_config, AST sandbox para `.py` y exclusión de `.cache/` y `*.lock`.
- Módulo `owf_dynamic/live_probe.py` para 3 sondas adversariales breves en CPU sobre GGUF (`max_tokens<=64` y timeout) con reporte explícito `SKIPPED_NO_RUNTIME` cuando falta runtime o `.gguf`.
- Orquestador `owf_dynamic/docker_runner.py` (`check_docker_available`, `build_docker_image`, `build_docker_run_command`, `run_dynamic_audit`) sin carga de pesos en el host y cálculo combinado del semáforo (`APROBADO`=0, `PRECAUCIÓN`=1, `BLOQUEAR`=2).
- CLI `owf-dynamic` (`scan`, `build-image`, `doctor`, `version`) reutilizando los exportadores de `owf_static.reporters`.
- Suite de pruebas unitarias e integración en `tests/test_owf_dynamic.py`.
