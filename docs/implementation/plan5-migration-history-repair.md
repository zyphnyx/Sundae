# PLAN5 migration history repair

Failure class: historical SQL mutation invalidated the clean bootstrap checksum
and changed the known actual checksum of the unresolved legacy lineage. The two
offline migration tests failed on `ca4a318`; their expected checksums were correct.

The creation commit `3dba210b7844a075f0e082f87007cc7b9d094ab8` contains the original
parent-aware SQL blob `a746222b26471b073b6b697ba6ea99353b954b62`. Commit
`c7a85ca0120a5058f4ebd543d56592233132d536` subsequently edited that historical file
to retain the full score when only one retrieval channel contributes. Restoring
the original bytes recovers the actual checksum
`7abd9ce888e6001287754589f7d778028694de54877d3246814cbadd45fbccb2` and the clean
bootstrap checksum `577508c5394c563ebaaa8de271963790993009d5538e7f90bb50fc034b9cdf30`.
The historical declared `b0e041...` checksum is preserved as unresolved.

Forward migration `20261006_0005_parent_aware_hybrid_scoring.sql` carries the existing
RPC definition and its restricted execute grants. The final function body matches
the observed development database body apart from explanatory comments; arguments,
return columns, active-run/organization/bot restrictions and pool limits are retained.
Both manifests register the new version with checksum
`d97eddcfd9f46de4964961e0d5632bc1c285f7c87d60cab2f308dd22a76a8fab`.

Two non-evaluation synthetic domains, harbor and orchard, verify rejection of a
tampered applied checksum and execution of only the unapplied forward migration.
The migration runner and SQL contract checks pass: 21 tests, zero HTTP requests.
The version-list assertions add the new forward entry; historical checksum
assertions remain unchanged. No database migration or ledger write was performed.

This repair does not resolve unknown historical deployed bytes. The legacy runner
still rejects its unresolved lineage. Local pgvector is unavailable, so a complete
fresh database bootstrap and vector execution parity have not been verified here.
The measured RAG candidate remains `ca4a318`; later source commits do not inherit
qualification from that diagnostic.
