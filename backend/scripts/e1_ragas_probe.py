"""Synthetic local-only structured and embedding probe for Ragas 0.4.3."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path


BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from evaluation.e1.local_judge import (  # noqa: E402
    OllamaGateway,
    build_ragas_direct_llm,
    loopback_only_network,
)


async def run() -> dict:
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.metrics.collections import AnswerRelevancy, ResponseGroundedness

    revision = "5617a9f61b028005a4858fdac845db406aefb181"
    snapshot = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-m3" / "snapshots" / revision
    embeddings = HuggingFaceEmbeddings(
        model=str(snapshot),
        device="cpu",
        local_files_only=True,
        normalize_embeddings=True,
    )
    gateway = OllamaGateway(num_predict=1024)
    llm = build_ragas_direct_llm(gateway)
    with loopback_only_network():
        groundedness = await ResponseGroundedness(llm).ascore(
            response="The sky is blue.",
            retrieved_contexts=["The sky is blue."],
        )
        relevancy = await AnswerRelevancy(llm, embeddings, strictness=3).ascore(
            user_input="What color is the sky?",
            response="The sky is blue.",
        )
    return {
        "probe": "synthetic_only",
        "response_groundedness": groundedness.value,
        "answer_relevancy": relevancy.value,
        "judge": gateway.summary(),
        "embedding": {"model": "BAAI/bge-m3", "revision": revision, "remote": False},
    }


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    print(json.dumps(asyncio.run(run()), ensure_ascii=False, indent=2))
