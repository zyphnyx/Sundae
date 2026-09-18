"""Restore missing H1.1 controlled documents through normal production ingestion.

This evaluation-only wrapper reuses the established B1-ENV-R bootstrap path,
but derives the 15 controlled source bindings from the already-frozen H1.1
manifest. It does not write the fixture, expected answers, chunks, or
embeddings directly.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from scripts import b1_env_r_bootstrap as bootstrap


BACKEND = Path(__file__).resolve().parents[1]
WORKSPACE = BACKEND.parent
MANIFEST = BACKEND / "evaluation" / "datasets" / "heterogeneous_v1_1.json"
DEFAULT_OUTPUT = BACKEND / "evaluation" / "baselines" / "h1-1-s-ingestion-state.json"
H11_ORG_ID = "b97b94ba-d2ba-41f0-882f-2b28512cf980"
H11_CONTROLLED_BOT_ID = "8ded7b71-1dbd-43d8-bd50-14c38faa5e9d"


def _specs() -> tuple[bootstrap.SourceSpec, ...]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    specs: list[bootstrap.SourceSpec] = []
    for item in manifest.get("corpus") or []:
        if item.get("lane") != "controlled":
            continue
        path = WORKSPACE / str(item["source_path"])
        specs.append(
            bootstrap.SourceSpec(
                name=str(item["filename"]),
                document_id=str(item["document_id"]),
                bot_id=str(item.get("bot_id") or H11_CONTROLLED_BOT_ID),
                sha256=str(item["sha256"]),
                case_ids=(),
                candidates=(path,),
            )
        )
    if len(specs) != 15:
        raise RuntimeError(f"expected 15 controlled H1.1 sources, found {len(specs)}")
    if any(spec.bot_id != H11_CONTROLLED_BOT_ID for spec in specs):
        raise RuntimeError("H1.1 controlled sources do not share the frozen controlled bot")
    return tuple(specs)


async def _run(timeout: float) -> dict:
    async def _ensure_h11_identity(client: object) -> None:
        await (
            client.table("organizations")
            .upsert(
                {
                    "id": H11_ORG_ID,
                    "name": "Sundae H1.1 Frozen Heterogeneous Evaluation",
                    "slug": "sundae-h1-1-frozen-heterogeneous-evaluation",
                    "status": "active",
                },
                on_conflict="id",
            )
            .execute()
        )
        await (
            client.table("bots")
            .upsert(
                {
                    "id": H11_CONTROLLED_BOT_ID,
                    "organization_id": H11_ORG_ID,
                    "name": "H1.1 Frozen Heterogeneous Evaluation Bot",
                    "is_active": True,
                },
                on_conflict="id",
            )
            .execute()
        )

    bootstrap.ORG_ID = H11_ORG_ID
    bootstrap.BOT_NAMES = {H11_CONTROLLED_BOT_ID: "H1.1 Frozen Heterogeneous Evaluation Bot"}
    bootstrap._ensure_identity = _ensure_h11_identity  # type: ignore[method-assign]
    bootstrap._source_specs = _specs  # type: ignore[method-assign]
    return await bootstrap.run(timeout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = asyncio.run(_run(args.timeout_seconds))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "document_count": len(result["ingestion"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
