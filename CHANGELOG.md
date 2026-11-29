<!-- Creado por Francisco Grandón Vergara -->

# Registro de Cambios

Todos los cambios notables de este proyecto se documentan en este archivo siguiendo el formato [Keep a Changelog](https://keepachangelog.com/es-ES/1.0.0/) y [Semantic Versioning](https://semver.org/lang/es/).

## [Unreleased]

### Añadido
- **`owf-static`**: Inspección remota previa del árbol de repositorios Hugging Face (`HfApi.list_repo_tree` con fallback a `model_info(..., files_metadata=True).siblings`), descarga selectiva de artefactos Pickle `<= 50 MiB`, emisión de `T1_REMOTE_PICKLE_UNSCANNED` (`HIGH`, `T1 += 15`, escalando a `BLOQUEAR`) para artefactos `> 50 MiB` o de tamaño desconocido, soporte para extensión `.ckpt` y clasificación `T1_NON_PICKLE_BINARY` / `T1_EXTENSION_MISMATCH`.
- Suite de pruebas de regresión en `owf-static/tests/test_owf_static.py`, `owf-dynamic/tests/test_owf_dynamic.py` y prueba E2E real en `tests/test_cli_e2e.py` invocando `owf-static.exe` y `owf-dynamic.exe` con `--json` bajo `PYTHONIOENCODING=cp1252`.

### Corregido
- **`owf-static`** y **`owf-dynamic`**: Implementado el parseo JSON determinista O(N) `_safe_json_loads` con tope multiplataforma `MAX_JSON_DEPTH = 512` (ignorando `{ } [ ]` dentro de strings JSON con escape `\"` y manteniendo captura de `RecursionError` como `ValueError`) en `sources.py`, `scanners.py` y `worker.py`, además de captura segura en `docker_runner.py` y pruebas unitarias con `RecursionError` mockeado.
- **`owf-static`**: Prevención de `RecursionError` en `_read_gguf_kv_pure_python` (`MAX_GGUF_ARRAY_DEPTH = 16`), `_read_safetensors_header_only`, `_extract_repo_context` (objetos `.json` anidados), `sources._collect_ollama_blobs_from_manifest` y `audit_remote_code_t2` (AST `.py`); detección de `.gguf` truncado tras `f.seek()`, captura de errores en fallback `gguf.GGUFReader`, `zlib.error` en archivos ZIP PyTorch y `(OverflowError, MemoryError, RecursionError)` en `pickletools.genops`.
- **`owf-static`**: Eliminación de falsos positivos `BLOQUEAR` sobre archivos `.bin` no-pickle (GGUF/Safetensors renombrados y ceros/GGML), resolución local explícita (`./`, `..\`, `/`, `C:\`) sin consultas erróneas a Hugging Face, exclusión de symlinks fuera de `root_path` (con propagación de `warnings`), tope `MAX_TEXT_READ_BYTES` (20 MiB) en `*config*.json` de T2, deduplicación de `T3_READ_ERROR` en `tokenizer_config.json`, detección de orden `arguments`/`name` con llaves `{...}` anidadas multilínea y serialización JSON segura (`ensure_ascii=True`) en consolas `cp1252` junto a sanitización ASCII en `render_discover_console([])`.
- **`owf-dynamic`**: Paridad de endurecimiento en `worker.py` (`_safe_is_zipfile`, límite `MAX_TEXT_READ_BYTES` y `RecursionError` en `_analyze_python_ast`, inspección de templates en Safetensors renombrados), permisos `--user <uid>:<gid>` en POSIX y alineación de licencia `Apache-2.0`.

### Cambiado
- **`README.md`**: Actualizada la tabla del semáforo CI/CD conforme a `risk.py` (escalado de `HIGH` crítico / `T1_REMOTE_PICKLE_UNSCANNED` / `T5_GHOST_TOOL_DETECTED` a `BLOQUEAR` `exit 2`), documentada la inspección automática remota en Hugging Face (`<= 50 MiB` para Pickle), el mapeo `--user <uid>:<gid>` en POSIX y el comportamiento real de `--gpu` con `--live-inference`.
- **`owf-static/pyproject.toml`** y **`owf-dynamic/pyproject.toml`**: Alineada la licencia a `Apache-2.0` (removiendo el clasificador `License ::` incompatible con PEP 639 en `setuptools >= 77`) y removidas dependencias no importadas (`fickling`, `safetensors`).

## [1.0.0] - 2026-11-29

### Añadido
- Monorepo público **OpenWeight Forensics (`owf-static` + `owf-dynamic`)** para auditoría forense de seguridad previa al despliegue de modelos de IA open-weight.
- **`owf-static` v1.0.0**: motor estático de solo lectura (sin `torch.load` ni `pickle.load`) con cobertura sobre T1 (serialización Pickle/PyTorch ZIP, Safetensors y GGUF), T2 (análisis AST de código remoto, `trust_remote_code`, `auto_map` y `custom_pipelines`), T3 (detección SSTI en Jinja2, `ImmutableSandboxedEnvironment`, directivas ocultas, desync multi-fuente y passthrough de delimitadores), T5 (herramientas fantasma y drift de orden `arguments`/`name`) y procedencia e integridad de artefactos.
- Resolución nativa de fuentes locales y remotas en `owf-static`: rutas locales, `ollama:<modelo:tag>`, `lmstudio:<modelo>`, caché local de Hugging Face y descarga selectiva sin pesos pesados desde `hf:<org/repo>`, URLs o `org/repo`.
- **`owf-dynamic` v1.0.0**: orquestador de análisis dinámico aislado en contenedores Docker endurecidos (`--network none`, `--read-only`, `--cap-drop=ALL`, `--security-opt no-new-privileges`, `--pids-limit 128`, `--memory 2g`, `--cpus 2.0`) con imágenes `owf-dynamic-probe:1.0` y `owf-dynamic-live:1.0` ejecutando bajo usuario no-root `owfuser`.
- Sonda adversarial opcional `--live-inference` en CPU (`max_tokens <= 64`, timeout acotado) sobre GGUF con detección de secuestro de delimitadores, secuestro de tool-calls y fuga de directivas ocultas.
- Semáforo unificado para CI/CD (`APROBADO`=0, `PRECAUCIÓN`=1, `BLOQUEAR`=2, error operativo=3) y exportación de reportes en consola Rich/ASCII, JSON, Markdown y HTML autocontenido con escape XSS.
- Suite de pruebas unitarias, de integración y E2E CLI (`owf-static/tests`, `owf-dynamic/tests`, `tests/test_cli_e2e.py`) y pipeline CI multiplataforma en GitHub Actions (`ubuntu-latest`, `windows-latest`, `macos-latest` con Python 3.10 y 3.12).
