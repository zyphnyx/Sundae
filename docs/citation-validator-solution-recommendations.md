# Citation Validator Recommendations

## 1. Identify the Problem

The citation follow-up is mostly working on the backend, but there are still correctness gaps before it should be considered production-ready.

### Problem A: Streaming UI Can Show Invalid Citations

In non-streaming chat, the backend can clean invalid citations and return the corrected answer in one response.

In streaming chat and widget SSE, the answer has already been sent token-by-token to the browser before citation post-processing runs. If the model streams an invalid citation like `[99]`, the backend later removes it internally, but the frontend may still display the already-streamed invalid citation.

Current behavior:

- LLM streams: `คำตอบ [99]`
- Backend post-processes and stores: `คำตอบ [1] [2]`
- Browser may still show: `คำตอบ [99]`

This means the database and UI can disagree.

### Problem B: Inbox Citations Are Not Clickable

WebChat citation markers are clickable and can open the document viewer.

Inbox citation markers are only rendered as visual markers with a tooltip. The walkthrough says citations are clickable, but the Inbox implementation does not currently attach an `onClick` handler.

### Problem C: Fallback Citations Can Overclaim Evidence

If the LLM forgets citations, the fallback appends every available source:

```text
Answer text [1] [2] [3]
```

This guarantees visible citations, but it does not prove that every source supports every claim in the answer. It is acceptable as a lightweight safety net, but it is not true claim-level validation.

### Problem D: Frontend Verification Is Blocked by Existing Unrelated Issues

Backend tests pass, but frontend `npm run build` is blocked by existing errors in `ProfilePage.tsx`.

This means citation UI changes have not been fully proven by a clean frontend build yet.

## 2. Propose Possible Solutions

### Solution 1: Add a `replace` SSE Event for Corrected Answers

Add a new SSE event type when post-processing changes the already-streamed answer in a way that cannot be represented as a suffix.

Example event:

```json
{
  "type": "replace",
  "content": "คำตอบที่ถูก clean แล้ว [1] [2]"
}
```

Frontend handling:

- `token`: append content to current assistant message.
- `replace`: replace the current assistant message content with corrected content.
- `done`: finish stream.

Recommended because:

- Fixes UI/database mismatch.
- Keeps streaming behavior.
- Handles both cleanup and fallback injection.

Tradeoff:

- Requires frontend SSE handler changes in WebChat and Widget.

### Solution 2: Delay Streaming Until Citation Post-processing Completes

Instead of streaming tokens immediately, buffer the full LLM answer server-side, post-process citations, then send the final corrected answer.

Recommended only if citation correctness is more important than streaming UX.

Pros:

- Simple correctness model.
- No partial invalid citations shown.
- No special `replace` event needed.

Cons:

- Loses real-time ChatGPT-style streaming.
- Slower perceived response.

### Solution 3: Keep Streaming, but Disable Citation Cleanup for Streamed Text

Only inject fallback citations as a suffix in streaming mode. Do not attempt invalid citation cleanup after streaming.

Pros:

- Minimal code change.
- Avoids backend/UI mismatch caused by silent cleanup.

Cons:

- Invalid citations like `[99]` may remain visible.
- Weakest correctness option.

Not recommended for production trust.

### Solution 4: Make Inbox Citation Markers Clickable

Add click behavior to Inbox citation markers similar to WebChat.

Implementation direction:

- Reuse the source index: `[1]` maps to `sources[0]`.
- On click, open the same document viewer or existing document preview flow used by Inbox source pills.
- If Inbox does not currently have viewer state, add a small local state similar to WebChat.

Recommended because:

- Makes report claim match actual behavior.
- Improves admin review workflow.

### Solution 5: Improve Fallback Citation Semantics

Short term:

- Keep fallback injection, but cap fallback citations to top 1-2 sources instead of all sources.

Better medium term:

- Add sentence-level citation validation.
- For each sentence, require at least one citation.
- Remove citations that do not map to retrieved chunks.
- Optionally run a lightweight lexical overlap check before allowing a citation.

Recommended path:

1. Keep current fallback for now.
2. Change fallback to append only `[1]` or top 2 sources.
3. Later replace with sentence-level validation.

### Solution 6: Unblock Frontend Verification Separately

Fix unrelated frontend build errors in `ProfilePage.tsx`, then rerun:

```powershell
cd frontend
npm.cmd run build
```

Also run targeted lint for citation-touched files:

```powershell
cd frontend
npm.cmd exec eslint src/pages/WebChatPage.tsx src/pages/InboxPage.tsx
```

Recommended because:

- Backend proof is already strong.
- Frontend citation rendering still needs clean build/lint proof.

## Recommended Implementation Order

1. Implement `replace` SSE event for WebChat and Widget.
2. Add frontend handling for `replace`.
3. Make Inbox citation markers clickable.
4. Add tests for streaming correction behavior.
5. Keep fallback citations, but consider limiting fallback to top 1-2 sources.
6. Fix unrelated frontend build blockers and rerun frontend verification.

## Acceptance Criteria

- If LLM streams invalid citation `[99]`, final visible browser message no longer shows `[99]`.
- Stored assistant message and visible assistant message match after citation correction.
- WebChat and Widget both handle `token`, `replace`, and `done` events.
- Inbox citation markers are clickable or the report no longer claims they are clickable.
- Backend citation tests pass.
- Frontend build or targeted frontend proof passes after unrelated blockers are fixed.
