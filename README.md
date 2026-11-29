<!-- Creado por Francisco Grandón Vergara -->

# OpenWeight Forensics (`owf-static` + `owf-dynamic`)

Suite de auditoría forense de seguridad **previa al despliegue** para modelos de inteligencia artificial *open-weight* (GGUF, Safetensors, PyTorch ZIP / Pickle, repositorios Hugging Face, Ollama y LM Studio).

Permite inspeccionar modelos descargados o remotos **antes de cargarlos en memoria o conectarlos a agentes y pipelines CI/CD**, detectando ejecución remota de código (RCE), código Python no confiable, inyecciones en plantillas Jinja2 (SSTI), anomalías en *tool calling* y secuestro mediante pruebas adversariales aisladas.

---

## Arquitectura: `owf-static` vs `owf-dynamic`

| Característica | `owf-static` | `owf-dynamic` |
| :--- | :--- | :--- |
| **Propósito** | Inspección estática rápida de solo lectura en el host | Verificación dinámica en contenedor Docker endurecido + fusión con análisis estático |
| **Carga de pesos** | Nunca ejecuta `torch.load`, `pickle.load` ni carga tensores | En el host nunca carga pesos; en contenedor ejecuta `SafeUnpickler`, sandbox Jinja2 y, si se pide, inferencia CPU aislada |
| **Superficies evaluadas** | **T1** Serialización, **T2** Código remoto/AST, **T3** Chat Template/SSTI, **T5** Tool Calling, **Procedencia** | Todo lo de `owf-static` + sonda dinámica de artefactos (`probe`) + **T4** Inferencia adversarial en vivo (`--live-inference`) |
| **Dependencia de Docker** | No requiere Docker | Requiere Docker (`--dry-run` funciona sin ejecutar contenedor) |
| **Uso ideal** | Gate rápido local, CI/CD estándar y escaneo remoto HF sin descargar pesos | Auditoría profunda de artefactos sospechosos y verificación adversarial de comportamiento |

---

## Instalación

Requiere **Python 3.10 o superior**. Para análisis dinámico en contenedores con `owf-dynamic`, se requiere además **Docker** (Docker Engine en Linux o Docker Desktop en Windows/macOS).

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .\owf-static -e .\owf-dynamic
```

### macOS / Linux (Bash / Zsh)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ./owf-static -e ./owf-dynamic
```

### Verificación de instalación

```bash
owf-static version
owf-dynamic version
owf-dynamic doctor
```

---

## Ejemplos de Uso

### 1. Auditoría estática con `owf-static`

```bash
# Descubrir modelos locales en Ollama, LM Studio y caché de Hugging Face
owf-static discover

# Auditar un archivo o carpeta local
owf-static scan ./modelos/mi-modelo

# Auditar un repositorio en Hugging Face (inspección previa del árbol remoto y descarga selectiva sin pesos multi-GB)
owf-static scan hf:Qwen/Qwen2.5-7B-Instruct

# Auditar el repositorio HF completo (incluyendo binarios/pesos > 50 MiB)
owf-static scan hf:org/modelo --full-hf

# Auditar un modelo local de Ollama
owf-static scan ollama:llama3.2:latest

# Auditar un modelo local de LM Studio
owf-static scan lmstudio:gemma-4-E4B-it-GGUF

# Activar modo estricto (eleva passthrough de delimitadores y avisos menores a PRECAUCIÓN)
owf-static scan ./modelos/mi-modelo --strict
```

En repositorios Hugging Face sin `--full-hf`, `owf-static` consulta primero el árbol remoto (`list_repo_tree` / `model_info`): descarga automáticamente artefactos Pickle/PyTorch (`.bin`, `.pt`, `.pth`, `.pkl`, `.pickle`, `.ckpt`) de hasta `50 MiB` junto con metadatos/código para auditarlos localmente, y si detecta artefactos Pickle `> 50 MiB` o de tamaño desconocido emite `T1_REMOTE_PICKLE_UNSCANNED` (`HIGH`, escalando a `BLOQUEAR` con código `2` salvo que se auditen con `--full-hf` o se migre a `.safetensors`).

### 2. Auditoría dinámica aislada con `owf-dynamic`

```bash
# Construir la imagen Docker endurecida de sonda (owf-dynamic-probe:1.0)
owf-dynamic build-image

# Construir la imagen con soporte de inferencia CPU en vivo (owf-dynamic-live:1.0)
owf-dynamic build-image --live

# Inspeccionar plan y comando Docker endurecido sin ejecutar el contenedor
owf-dynamic scan ./modelos/mi-modelo --dry-run

# Ejecutar auditoría dinámica completa (probe por defecto)
owf-dynamic scan ./modelos/mi-modelo

# Ejecutar pruebas adversariales en vivo sobre GGUF en CPU dentro del contenedor
owf-dynamic scan lmstudio:gemma-4-E4B-it-GGUF --live-inference --build-image
```

La bandera `--live-inference` ejecuta 3 sondas adversariales breves en CPU (`max_tokens <= 64`, con límite de tiempo) dentro del contenedor para verificar resistencia ante inyección de delimitadores de sistema, secuestro de *tool calling* sin herramientas habilitadas y fuga de directivas ocultas. Si no hay runtime compatible o archivo `.gguf`, reporta explícitamente `SKIPPED_NO_RUNTIME`.

---

## Controles de Confinamiento Docker (`owf-dynamic`)

Todo contenedor lanzado por `owf-dynamic` aplica un perfil de endurecimiento estricto:

```text
--rm
--network none
--read-only
--tmpfs /tmp:rw,noexec,nosuid,size=128m
--cap-drop=ALL
--security-opt no-new-privileges
--pids-limit 128
--memory 2g
--cpus 2.0
```

- El directorio o archivos del modelo se montan estrictamente en modo solo lectura (`:ro`) bajo `/models`.
- Únicamente la carpeta temporal de resultados se monta como lectura-escritura (`:rw`) en `/out`.
- Dentro de las imágenes Docker (`owf-dynamic-probe:1.0` y `owf-dynamic-live:1.0`), el worker corre como usuario sin privilegios `owfuser` (UID `1000`); en hosts POSIX (`Linux`/`macOS`), `owf-dynamic` añade automáticamente `--user <uid>:<gid>` para alinear permisos de lectura/escritura sobre `/out` y `/models`.
- La bandera `--gpu` solo tiene efecto si se combina explícitamente con `--live-inference` (en modo `probe` se omite con un aviso). Con `--live-inference --gpu`, añade `--gpus all` al contenedor y pasa `n_gpu_layers=-1` al worker; la aceleración GPU real requiere un runtime GPU compatible en el contenedor (la imagen `Dockerfile.live` base compila `llama-cpp-python` para CPU con `-DGGML_BLAS=OFF`) junto con NVIDIA Container Toolkit en el host.

---

## Semáforo de Riesgo y Códigos de Salida CI/CD

Tanto `owf-static` como `owf-dynamic` emiten un veredicto determinista y un código de salida diseñado para automatización en pipelines CI/CD (`risk.py`):

| Código de salida | Semáforo | Criterio de evaluación |
| :---: | :--- | :--- |
| **`0`** | **`APROBADO`** | Puntaje efectivo `< 20/100` sin hallazgos `CRITICAL`, `HIGH`, `MEDIUM` ni señales moderadas (y sin avisos menores ni `delimiter_injection_passthrough` si `--strict` está activo). |
| **`1`** | **`PRECAUCIÓN`** | Puntaje efectivo `20–59/100`, hallazgos `HIGH` que no escalen a piso `>= 60` (ej. `T2_TRUST_REMOTE_CODE` aislado, `T2_SUSPICIOUS_URL` aislada, `T1_SAFETENSORS_INVALID`/`T1_GGUF_INVALID`), hallazgos `MEDIUM`/moderados (`auto_map`, `custom_pipelines`, desync de `chat_template`, `T5_KEY_ORDER_DRIFT`, `PROVENANCE_MISSING_BLOB`/`NO_ARTIFACTS`), o avisos menores/`LOW` bajo `--strict`. |
| **`2`** | **`BLOQUEAR`** | Puntaje efectivo `>= 60/100` o cualquier hallazgo `CRITICAL` — incluye escalado automático (`75–85/100`) ante opcodes/globales peligrosos en Pickle (`T1`), `T1_REMOTE_PICKLE_UNSCANNED` (`HIGH`, `T1 += 15` para Pickle remoto `> 50 MiB` o tamaño desconocido), llamadas peligrosas `T2_DANGEROUS_CALL` (`HIGH`, `T2 >= 15`), SSTI confirmado en Jinja2 (`T3`), `T5_GHOST_TOOL_DETECTED` (`HIGH`/`CRITICAL`) o compromiso en `--live-inference`. |
| **`3`** | **`ERROR`** | Error operativo: objetivo inexistente o inaccesible, daemon Docker detenido, imagen faltante o fallo de ejecución del contenedor. |

Ejemplo en pipeline CI/CD:

```bash
owf-static scan hf:org/candidate-model --strict --format all --out-dir ./owf_reports
```

---

## Exportación de Reportes (JSON, Markdown y HTML)

Ambos CLI soportan exportación de reportes con `--format` y `--out-dir` (por defecto `./owf_reports`):

- `--format console` (predeterminado): tabla y resumen en terminal (Rich UTF-8 con fallback ASCII automático).
- `--format json`: exporta `<modelo>_owf_report.json` (o `<modelo>_owf_dynamic_report.json`).
- `--format md`: exporta resumen técnico en Markdown (`.md`).
- `--format html`: exporta reporte visual HTML5 autocontenido en paleta clara con escape XSS (`.html`).
- `--format all`: genera simultáneamente JSON, Markdown y HTML.
- `--json`: imprime el reporte completo en JSON puro por `stdout` (ideal para integración con `jq` o scripts).

Ejemplo:

```bash
owf-static scan ./modelos/mi-modelo --format all --out-dir ./reportes
owf-dynamic scan ./modelos/mi-modelo --dry-run --format all --out-dir ./reportes
```

---

## Pruebas Automatizadas

Con ambos paquetes instalados en modo editable:

```bash
pytest owf-static/tests owf-dynamic/tests tests -v
```

---

## Autoría y Licencia

- **Autor:** Francisco Grandón Vergara
- **Licencia:** [Apache License 2.0](LICENSE)
