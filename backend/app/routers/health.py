"""Liveness, release-readiness, and authenticated system metrics."""

import json
import logging
from pathlib import Path

import httpx
import psutil
from fastapi import APIRouter, Depends, Response, status

from app.core.auth import require_platform_admin
from app.core.config import get_settings
from app.core.database import get_supabase

_HAS_GPU = False
GPUtil = None


def _try_load_gputil():
    global _HAS_GPU, GPUtil
    try:
        import GPUtil as _gpu

        GPUtil = _gpu
        _HAS_GPU = True
    except (ImportError, Exception):
        _HAS_GPU = False


logger = logging.getLogger(__name__)
router = APIRouter(tags=["Health"])
_BACKEND_ROOT = Path(__file__).resolve().parents[2]


def _release_requirements() -> tuple[str, str, str, str]:
    model_lock = json.loads(
        (_BACKEND_ROOT / "models.lock.json").read_text(encoding="utf-8")
    )
    migration_manifest = json.loads(
        (_BACKEND_ROOT / "migrations" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    migration = migration_manifest["migrations"][-1]
    return (
        model_lock["ollama"]["runtime_version"],
        model_lock["ollama"]["model"],
        model_lock["ollama"]["manifest_digest"],
        f"{migration['version']}:{migration['checksum_sha256']}",
    )


async def _readiness_checks() -> dict[str, bool]:
    settings = get_settings()
    locked_runtime, locked_model, locked_digest, migration_requirement = (
        _release_requirements()
    )
    migration_version, migration_checksum = migration_requirement.split(":", 1)
    ollama_reachable = False
    ollama_runtime_ready = False
    ollama_model_ready = False
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            version_response = await client.get(
                f"{settings.ollama_base_url}/api/version"
            )
            ollama_runtime_ready = (
                version_response.status_code == 200
                and version_response.json().get("version") == locked_runtime
            )
            response = await client.get(f"{settings.ollama_base_url}/api/tags")
            ollama_reachable = response.status_code == 200
            if ollama_reachable:
                models = response.json().get("models", [])
                ollama_model_ready = any(
                    item.get("name") == locked_model
                    # Ollama's API returns the bare hex digest while the
                    # lockfile stores the canonical sha256: form.
                    and f"sha256:{item.get('digest', '')}" == locked_digest
                    for item in models
                )
    except Exception as exc:
        logger.warning("Ollama readiness check failed: %s", exc)

    supabase_reachable = False
    schema_current = False
    try:
        supabase = get_supabase()
        await (supabase.table("organizations").select("id").limit(1)).execute()
        supabase_reachable = True
        result = await (
            supabase.table("sundae_schema_migrations")
            .select("version,checksum_sha256")
            .eq("version", migration_version)
            .limit(1)
        ).execute()
        schema_current = any(
            row.get("checksum_sha256") == migration_checksum
            for row in (result.data or [])
        )
    except Exception as exc:
        logger.warning("Supabase readiness check failed: %s", exc)

    return {
        "backend": True,
        "ollama": ollama_reachable,
        "ollama_runtime": ollama_runtime_ready,
        "ollama_model": ollama_model_ready,
        "supabase": supabase_reachable,
        "schema": schema_current,
        "configured_model": settings.llm_model == locked_model,
    }


@router.get("/health/live")
async def liveness_check() -> dict:
    """Process liveness without contacting any dependency."""

    return {"status": "ok", "services": {"backend": True}}


@router.get("/health/ready")
async def readiness_check(response: Response) -> dict:
    """Release readiness including schema checksum and model digest."""

    services = await _readiness_checks()
    ready = all(services.values())
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ok" if ready else "not_ready", "services": services}


@router.get("/health")
async def health_check() -> dict:
    """Backward-compatible aggregate health response."""

    checks = await _readiness_checks()
    overall = "ok" if all(checks.values()) else "degraded"
    return {
        "status": overall,
        "services": {
            "backend": True,
            "ollama": checks["ollama"],
            "supabase": checks["supabase"],
        },
    }


@router.get("/health/metrics")
async def system_metrics(_user=Depends(require_platform_admin)) -> dict:
    """Return current CPU, RAM, disk, GPU, and network usage.

    Host-level resource stats are platform-operational data, so this endpoint is
    restricted to platform admin/support. Tenant organizations have no need for
    server metrics and must not be able to read them.
    """

    cpu_percent = psutil.cpu_percent(interval=0.5)
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage("/")

    gpu_list: list[dict] = []
    if not _HAS_GPU:
        _try_load_gputil()
    if _HAS_GPU:
        try:
            for gpu in GPUtil.getGPUs():
                gpu_list.append(
                    {
                        "id": gpu.id,
                        "name": gpu.name,
                        "load_percent": round(gpu.load * 100, 1),
                        "memory_used_mb": round(gpu.memoryUsed),
                        "memory_total_mb": round(gpu.memoryTotal),
                        "temperature": gpu.temperature,
                    }
                )
        except Exception:
            pass

    network = psutil.net_io_counters()
    return {
        "cpu_percent": cpu_percent,
        "ram_total_gb": round(memory.total / (1024**3), 2),
        "ram_used_gb": round(memory.used / (1024**3), 2),
        "ram_percent": memory.percent,
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_used_gb": round(disk.used / (1024**3), 2),
        "disk_percent": disk.percent,
        "gpu": gpu_list,
        "net_sent_mb": round(network.bytes_sent / (1024**2), 2),
        "net_recv_mb": round(network.bytes_recv / (1024**2), 2),
    }
