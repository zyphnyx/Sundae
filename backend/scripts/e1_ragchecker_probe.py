"""Synthetic local-only parser/integration probe for RAGChecker 0.1.9."""

from __future__ import annotations

import json
import sys
from pathlib import Path


BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from evaluation.e1.local_judge import OllamaGateway, apply_local_only_environment  # noqa: E402


def main() -> int:
    apply_local_only_environment()
    from ragchecker import RAGChecker, RAGResults
    from ragchecker.metrics import all_metrics

    payload = {
        "results": [
            {
                "query_id": "E1-SYNTHETIC-PROBE",
                "query": "What color is the sky in the supplied sentence?",
                "gt_answer": "The sky is blue.",
                "response": "The sky is blue.",
                "retrieved_context": [
                    {"doc_id": "synthetic-local", "text": "The sky is blue."}
                ],
            }
        ]
    }
    gateway = OllamaGateway(num_predict=1000)
    results = RAGResults.from_json(json.dumps(payload))
    evaluator = RAGChecker(
        extractor_name="custom/gemma4:12b",
        checker_name="custom/gemma4:12b",
        batch_size_extractor=1,
        batch_size_checker=1,
        custom_llm_api_func=gateway.batch,
    )
    evaluator.evaluate(results, all_metrics)
    print(json.dumps({
        "probe": "synthetic_only",
        "metrics": results.metrics,
        "result": results.results[0].to_dict(),
        "judge": gateway.summary(),
    }, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
