"""Run the explicitly opt-in P0.1 hidden holdout suite.

The regular quality command refuses manifests marked ``holdout`` unless the
caller opts in. Keeping this small wrapper separate makes accidental tuning
against the holdout less likely and gives CI a distinct command to protect.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from scripts.evaluate_quality import run


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sundae P0.1 hidden holdout")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("evaluation/quality_holdout/manifest.json"),
    )
    parser.add_argument("--org-id", required=True)
    parser.add_argument("--bot-id", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/quality-p0.1-holdout.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    code = asyncio.run(
        run(
            manifest_path=args.manifest,
            organization_id=args.org_id,
            bot_id=args.bot_id,
            mode="full",
            output=args.output,
            allow_holdout=True,
        )
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
