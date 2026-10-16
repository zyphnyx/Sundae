"""Offline finalizer projection using frozen generation and reviewer decisions.

This is not live generation or scoring. Reviewer indices are projected only
onto identical claims that passed the original deterministic verifier.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))


def disable_network():
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def guard(original):
        def connect(sock, address):
            if sys._getframe(1).f_code.co_name == '_fallback_socketpair':
                return original(sock, address)
            raise AssertionError('Offline projection forbids network connections')
        return connect

    socket.socket.connect = guard(original_connect)
    socket.socket.connect_ex = guard(original_connect_ex)
    import httpx

    async def deny_async(*args, **kwargs):
        raise AssertionError('Offline projection forbids HTTP')

    def deny_sync(*args, **kwargs):
        raise AssertionError('Offline projection forbids HTTP')

    httpx.AsyncHTTPTransport.handle_async_request = deny_async
    httpx.HTTPTransport.handle_request = deny_sync


async def project(record):
    from app.services import lean_answer as lean
    from app.services import lean_verification as verification
    from app.services.answer_spec import answer_spec_from_dict
    from app.services.lean_source_spans import catalog_source_spans
    from app.services.rag_pipeline import RerankedResult
    from app.services.refusal_utils import has_explicit_negation

    captured = record.get('generation_trace') or {}
    evidence = captured.get('_lean_private_evidence') or {}
    attempts = captured.get('_lean_private_generation') or []
    summary = {'id': record['id'], 'observed_outcome': record['outcome'],
               'observed_answer_sha256': hashlib.sha256(record.get('generated_answer', '').encode()).hexdigest()}
    if not attempts or not evidence.get('sources'):
        return {**summary, 'projection_status': 'no_captured_generation'}
    parent_by_id = {p['id']: p for p in record.get('selected_parent_chunks', [])}
    parents = [SimpleNamespace(**parent_by_id[s['parent_id']]) for s in evidence['sources']]
    plan_data = record['plan']
    plan = SimpleNamespace(answer_spec=answer_spec_from_dict(plan_data['answer_spec']),
        standalone_query=plan_data['standalone_query'], original_query=plan_data['original_query'],
        resolved_documents=tuple(SimpleNamespace(**d) for d in plan_data.get('resolved_documents', [])))
    # These projections cover non-locator questions only; never fabricate a
    # resolved structural boundary or its ownership proof.
    if plan_data.get('locator_plan', {}).get('mentions'):
        return {**summary, 'projection_status': 'structural_replay_not_supported'}
    rag = RerankedResult(parents, [p.text for p in parents],
        retrieval_trace=record.get('retrieval_trace') or {},
        context_omitted_parent_ids=tuple(evidence.get('omitted_parent_ids', [])))
    planned = SimpleNamespace(plan=plan, rag_result=rag,
        locator_plan=SimpleNamespace(mentions=(), resolutions=()), answer_path='lean')
    config = record['generation_provenance']['config']
    settings = lean.get_settings()
    for key, value in config.items():
        if hasattr(settings, key):
            setattr(settings, key, value)
    spans = catalog_source_spans(parents)
    raw = attempts[-1]['output']
    draft = lean.LeanDraft.model_validate(lean.normalize_span_payload(json.loads(raw), spans))
    draft, valid = verification.resolve_evidence_spans(draft, spans,
        {i: p.text for i, p in enumerate(parents, 1)}, stage='offline_original')
    # Load only the pure historical predicate, never historical application
    # entrypoints. The module globals and model types remain explicit/current.
    commit = record['generation_provenance']['git_commit']
    source = subprocess.run(['git', 'show', f'{commit}:backend/app/services/lean_verification.py'],
        cwd=ROOT, capture_output=True, check=True).stdout.decode('utf-8')
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'check_claim')
    namespace = {**vars(verification), 'has_explicit_negation': has_explicit_negation}
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<historical-pure-predicate>', 'exec'), namespace)
    q = plan.standalone_query
    qnums = verification.numbers(q) | verification.thai_word_numbers(q) | verification.english_word_numbers(q)
    original_checks = [namespace['check_claim'](c, draft, valid, parents, qnums, q) for c in draft.claims]
    current_checks = [verification.check_claim(c, draft, valid, parents, qnums, q) for c in draft.claims]
    original_kept = [claim for claim, _ in original_checks if claim is not None]
    frozen = captured.get('lean_support')
    unreviewed = [i for i, ((old, _), (new, _)) in enumerate(zip(original_checks, current_checks), 1)
                  if old is None and new is not None]
    summary['deterministic_verification'] = [
        {'claim_index': i, 'text': claim.text, 'original_pass': old[0] is not None,
         'current_pass': new[0] is not None, 'current_reason': new[1]}
        for i, (claim, old, new) in enumerate(zip(draft.claims, original_checks, current_checks), 1)]
    summary['newly_admitted_unreviewed_claims'] = unreviewed
    if unreviewed:
        return {**summary, 'projection_status': 'review_required', 'projected_outcome': None,
                'limitation': 'Newly admitted claims never reached the captured reviewer. No verdict or end-to-end outcome is invented.'}

    def identity(claim, table):
        return (claim.text, tuple((table[i - 1].source, table[i - 1].span_id, table[i - 1].quote)
                                  for i in claim.evidence))

    async def review(_planned, current):
        if not isinstance(frozen, dict) or len(frozen['supported']) != len(original_kept):
            raise ValueError('lean_review_malformed_response')
        positions = defaultdict(deque)
        for index, claim in enumerate(original_kept):
            positions[identity(claim, draft.evidence)].append(index)
        selected = []
        for claim in current.claims:
            matches = positions[identity(claim, current.evidence)]
            if not matches:
                raise ValueError('lean_review_malformed_response')
            selected.append(matches.popleft())
        remap = {old + 1: new for new, old in enumerate(selected, 1)}
        payload = dict(frozen)
        for name in ('supported', 'entities_complete', 'items_supported', 'entity_mentions'):
            if isinstance(payload.get(name), list):
                payload[name] = [payload[name][i] for i in selected]
        if payload.get('field_support') is not None:
            payload['field_support'] = {key: [remap[i] for i in indices if i in remap]
                                        for key, indices in payload['field_support'].items()}
        return lean.SupportReview.model_validate(payload)

    trace = {}
    result = await lean.finalize_lean_response(raw, planned, trace=trace, review_fn=review)
    projected = ('PARTIAL' if result.partial else 'ANSWERED') if result.answer else (
        'REFUSED' if result.refused else 'INSUFFICIENT_EVIDENCE')
    return {**summary, 'projection_status': 'frozen_reviewer_projection', 'projected_outcome': projected,
            'projected_rejection_reason': result.rejection_reason, 'projected_partial': result.partial,
            'projected_answer_sha256': hashlib.sha256((result.answer or '').encode()).hexdigest(),
            'dropped': [{'text': text, 'reason': reason} for text, reason in result.dropped],
            'derived_review': trace.get('_lean_private_derived_review'),
            'scope_completeness': trace.get('lean_scope_completeness'),
            'limitation': 'Frozen reviewer decisions are reused only for identical surviving claims. No new entity audit or scope review is invented; live recovery is unproven.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--ids', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    disable_network()
    before = args.raw.read_bytes()
    records = {r['id']: r for r in json.loads(before)}

    async def run():
        return [await project(records[cid]) for cid in args.ids]

    rows = asyncio.run(run())
    assert args.raw.read_bytes() == before
    output = {'kind': 'offline_frozen_reviewer_projection', 'raw_path': str(args.raw),
              'raw_sha256': hashlib.sha256(before).hexdigest(), 'live_calls': 0, 'cases': rows}
    with args.output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps([{k: v for k, v in row.items() if k not in ('dropped', 'limitation', 'deterministic_verification')}
                      for row in rows], indent=2))


if __name__ == '__main__':
    main()
