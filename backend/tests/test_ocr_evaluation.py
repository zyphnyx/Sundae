"""Model-free tests for the offline OCR corpus evaluator."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts.evaluate_ocr_corpus import (
    CER_SOURCE_CANONICAL,
    CER_SOURCE_RETRIEVAL_FALLBACK,
    CorpusItem,
    ManifestError,
    calculate_cer,
    calculate_page_metrics,
    discover_directory,
    evaluate_item,
    load_manifest,
)


def test_calculate_cer_normalizes_unicode_and_reports_exact_distance():
    canonically_equivalent = calculate_cer("caf\u00e9", "cafe\u0301")
    assert canonically_equivalent.edit_distance == 0
    assert canonically_equivalent.cer == 0.0

    one_substitution = calculate_cer("hello   world", "hello wurld")
    assert one_substitution.reference_char_count == 11
    assert one_substitution.edit_distance == 1
    assert one_substitution.cer == pytest.approx(1 / 11)


@pytest.mark.parametrize(
    ("reference", "prediction", "expected_distance"),
    [
        ("", "ocr", 3),
        ("kitten", "sitting", 3),
        ("a", "ab", 1),
        ("ab", "a", 1),
        ("สวัสดี", "สวัดดี", 1),
    ],
)
def test_calculate_cer_handles_insertions_deletions_and_unicode(
    reference, prediction, expected_distance
):
    assert calculate_cer(reference, prediction).edit_distance == expected_distance


def test_calculate_page_metrics_reports_missing_and_unexpected_pages():
    segments = [
        SimpleNamespace(page_start=1, page_end=1),
        SimpleNamespace(page_start=3, page_end=4),
        SimpleNamespace(page_start=None, page_end=None),
        SimpleNamespace(page_start=7, page_end=7),
    ]

    metrics = calculate_page_metrics(
        segments,
        page_count=7,
        expected_page_count=4,
    )

    assert metrics.covered_pages == [1, 3, 4, 7]
    assert metrics.covered_page_count == 3
    assert metrics.coverage_denominator_pages == 4
    assert metrics.coverage_ratio == 0.75
    assert metrics.missing_pages == [2]
    assert metrics.unexpected_covered_pages == [7]


def test_load_manifest_resolves_relative_source_and_ground_truth(tmp_path):
    documents = tmp_path / "documents"
    truths = tmp_path / "truths"
    documents.mkdir()
    truths.mkdir()
    source = documents / "policy.pdf"
    truth = truths / "policy.txt"
    source.write_bytes(b"%PDF-offline-fixture")
    truth.write_text("approved policy text", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "id": "thai-policy",
                        "path": "documents/policy.pdf",
                        "ground_truth": "truths/policy.txt",
                        "expected_page_count": 3,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    [item] = load_manifest(manifest)

    assert item.document_id == "thai-policy"
    assert item.source_path == source.resolve()
    assert item.ground_truth_path == truth.resolve()
    assert item.expected_page_count == 3


def test_directory_discovery_mirrors_ground_truth_tree(tmp_path):
    corpus = tmp_path / "corpus"
    truths = tmp_path / "truths"
    (corpus / "scans").mkdir(parents=True)
    (truths / "scans").mkdir(parents=True)
    source = corpus / "scans" / "page.png"
    truth = truths / "scans" / "page.txt"
    source.write_bytes(b"not-loaded-by-this-test")
    truth.write_text("expected", encoding="utf-8")
    (corpus / "ignored.txt").write_text("not a document", encoding="utf-8")

    [item] = discover_directory(corpus, ground_truth_directory=truths)

    assert item.document_id == "scans/page.png"
    assert item.source_path == source.resolve()
    assert item.ground_truth_path == truth.resolve()


def test_evaluate_item_uses_injected_parser_without_loading_models(tmp_path):
    source = tmp_path / "native.pdf"
    source.write_bytes(b"%PDF-model-free-fixture")
    item = CorpusItem(
        document_id="native",
        source_path=source,
        ground_truth_text="hello world",
        expected_page_count=2,
    )
    settings = object()

    def fake_parser(
        file_bytes,
        file_name,
        *,
        settings,
        include_canonical_text,
    ):
        assert file_bytes == b"%PDF-model-free-fixture"
        assert file_name == "native.pdf"
        assert settings is test_settings
        assert include_canonical_text is True
        return SimpleNamespace(
            segments=[
                SimpleNamespace(
                    text="Repeated heading | hello world",
                    page_start=1,
                    page_end=1,
                )
            ],
            canonical_text="hello world",
            page_count=2,
            failed_pages=(),
            parser_name="docling",
            parser_version="test",
            text_char_count=30,
        )

    test_settings = settings
    result = evaluate_item(item, settings=settings, parser=fake_parser)

    assert result["success"] is True
    assert result["page_count"] == 2
    assert result["covered_pages"] == [1]
    assert result["missing_pages"] == [2]
    assert result["coverage_ratio"] == 0.5
    assert result["cer"]["cer"] == 0.0
    assert result["cer_prediction_source"] == CER_SOURCE_CANONICAL


@pytest.mark.parametrize("canonical_text", [None, "   "])
def test_evaluate_item_labels_retrieval_segment_cer_fallback(
    tmp_path, canonical_text
):
    source = tmp_path / "legacy.pdf"
    source.write_bytes(b"%PDF-legacy-fixture")
    item = CorpusItem(
        document_id="legacy",
        source_path=source,
        ground_truth_text="retrieval text",
    )

    def legacy_parser(
        _file_bytes,
        _file_name,
        *,
        settings,
        include_canonical_text,
    ):
        assert settings is test_settings
        assert include_canonical_text is True
        parsed = SimpleNamespace(
            segments=[
                SimpleNamespace(text="retrieval text", page_start=1, page_end=1)
            ],
            page_count=1,
            failed_pages=(),
            parser_name="docling",
            parser_version="legacy",
            text_char_count=14,
        )
        if canonical_text is not None:
            parsed.canonical_text = canonical_text
        return parsed

    test_settings = object()
    result = evaluate_item(item, settings=test_settings, parser=legacy_parser)

    assert result["success"] is True
    assert result["cer"]["cer"] == 0.0
    assert result["cer_prediction_source"] == CER_SOURCE_RETRIEVAL_FALLBACK


def test_manifest_rejects_boolean_page_count(tmp_path):
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"%PDF-offline-fixture")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "path": "scan.pdf",
                        "expected_page_count": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ManifestError, match="positive integer"):
        load_manifest(manifest)
