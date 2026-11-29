#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Creado por Francisco Grandón Vergara
"""
owf-dynamic: Auditoría dinámica aislada en contenedores Docker endurecidos
para modelos Open-Weight (sonda rápida de artefactos + inferencia CPU opcional).
"""

from __future__ import annotations

from owf_dynamic.docker_runner import (
    build_docker_image,
    build_docker_run_command,
    check_docker_available,
    run_dynamic_audit,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "build_docker_image",
    "build_docker_run_command",
    "check_docker_available",
    "run_dynamic_audit",
]
