from copy import deepcopy
import hashlib
import json

import pytest

from evaluation.benchmark_reliability import stable_fingerprint
from evaluation.plan5_judge_variability import main, measure


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["harbor", "laboratory"])
async def test_three_independent_judgments_preserve_fixed_outputs(domain):
    records = [{"id": domain, "generated_answer": "Synthetic fixed output", "generation_provenance": {"split": "dev"}}]
    original = deepcopy(records)
    calls = []
    async def judge(record):
        calls.append(record)
        record["generated_answer"] = "mutated by caller"
        return {"judge_status": "completed", "passed": len(calls) != 2, "faithfulness": 1.0}
    result = await measure(records, judge, pacing_seconds=0)
    assert len(calls) == 3 and records == original
    assert result["all_judgments_complete"] and result["cases_with_boolean_disagreement"] == 1
    assert not result["generation_rerun"] and result["qualification"] == "pending"


@pytest.mark.asyncio
async def test_holdout_or_incomplete_judgments_cannot_supply_development_variability():
    async def failed_judge(record):
        return {"judge_status": "auth_error"}
    with pytest.raises(ValueError):
        await measure([{"generation_provenance": {"split": "holdout"}}], failed_judge, pacing_seconds=0)
    result = await measure([{"id": "synthetic", "generation_provenance": {"split": "dev"}}], failed_judge, pacing_seconds=0)
    assert not result["all_judgments_complete"]
    assert result["private_results"][0]["pass_verdict_agreement"] is None


def test_entry_point_writes_complete_immutable_aggregate_with_fresh_verdicts(
    tmp_path, monkeypatch
):
    import httpx
    from evaluation import run_archetype_benchmark as runner

    records = [
        {
            "id": f"synthetic-{index:02d}",
            "generated_answer": "Synthetic fixed output",
            "generation_provenance": {"split": "dev"},
        }
        for index in range(33)
    ]
    raw_path = tmp_path / "fixed-dev-raw.json"
    raw_path.write_text(json.dumps(records), encoding="utf-8")
    original_raw = raw_path.read_bytes()
    original_sha256 = hashlib.sha256(original_raw).hexdigest()
    output_path = tmp_path / "variability-private.json"
    client_events = []
    calls_by_case = {}

    class FakeHttpxClient:
        def __enter__(self):
            client_events.append("entered")
            return self

        def __exit__(self, exc_type, exc, traceback):
            client_events.append("exited")

    fake_client = FakeHttpxClient()

    def evaluator(case_result, *, client):
        assert client is fake_client
        case_id = case_result["id"]
        call_number = calls_by_case.get(case_id, 0) + 1
        calls_by_case[case_id] = call_number
        case_result["generated_answer"] = "mutated private copy"
        disagrees = case_id == "synthetic-00" and call_number == 2
        return {
            "judge_status": "completed",
            "passed": not disagrees,
            "faithfulness": 0.8 + call_number / 100,
            "answer_relevance": 1.0,
            "fresh_verdict": call_number,
        }

    monkeypatch.setattr(runner, "evaluate_with_gemini", evaluator)
    monkeypatch.setattr(runner, "JUDGE_MODEL", "synthetic-independent-judge")
    monkeypatch.setattr(httpx, "Client", lambda: fake_client)
    main([
        "--private-dev-raw", str(raw_path),
        "--sha256", original_sha256,
        "--output", str(output_path),
    ], pacing_seconds=0)

    assert raw_path.read_bytes() == original_raw
    assert client_events == ["entered", "exited"]
    assert len(calls_by_case) == 33
    assert set(calls_by_case.values()) == {3}

    private = json.loads(output_path.read_text(encoding="utf-8"))
    aggregate_path = output_path.with_name("variability-private-aggregate.json")
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    assert "private_results" not in aggregate
    assert private["private_results"][0]["judgments"][0]["fresh_verdict"] == 1
    assert private["private_results"][0]["judgments"][1]["fresh_verdict"] == 2
    assert private["private_results"][0]["judgments"][2]["fresh_verdict"] == 3
    assert aggregate["source_raw_sha256"] == original_sha256
    assert aggregate["original_raw_sha256"] == original_sha256
    assert aggregate["fixed_output_fingerprint"] == stable_fingerprint(records)
    assert aggregate["independent_judge_model"] == "synthetic-independent-judge"
    assert aggregate["cases"] == 33
    assert aggregate["completed_judgments"] == 99
    assert aggregate["all_judgments_complete"] is True
    assert aggregate["unresolved_boolean_disagreements"] == 1
    assert aggregate["boolean_disagreement_adjudication_status"] == "pending"
    assert aggregate["artifact_fingerprint"] == hashlib.sha256(output_path.read_bytes()).hexdigest()


def test_entry_point_requires_exactly_33_development_outputs(tmp_path):
    records = [
        {"id": f"synthetic-{index}", "generation_provenance": {"split": "dev"}}
        for index in range(32)
    ]
    raw_path = tmp_path / "too-small.json"
    raw_path.write_text(json.dumps(records), encoding="utf-8")
    output_path = tmp_path / "must-not-exist.json"

    with pytest.raises(SystemExit):
        main([
            "--private-dev-raw", str(raw_path),
            "--sha256", hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            "--output", str(output_path),
        ])

    assert not output_path.exists()
