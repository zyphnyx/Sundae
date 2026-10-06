# Sundae database migrations

`manifest.json` is the canonical migration order for deploys. The first entry
is one logical P3 baseline composed from explicitly allowlisted SQL sources.
Unsafe instance-specific seeds and obsolete duplicate migrations are not part
of the baseline. Required `documents` (private) and `org_logos` (public)
Storage buckets are created by the baseline; no dashboard setup is required.

The runner stores immutable SHA-256 checksums in
`public.sundae_schema_migrations`. Applied SQL must never be edited; add a new
version instead.

The historical `20260811_0002` declared checksum remains unresolved. Its source
has been restored to the original repository bytes; this does not establish
which bytes an older database applied. The clean bootstrap lineage retains its
verified baseline checksum. The existing hybrid scoring fallback is carried
by `20261006_0005`, after the title migrations, instead of changing either
baseline. The runner continues to reject execution of an unresolved lineage;
existing deployments require a separately reviewed maintenance procedure.

```powershell
$env:SUPABASE_DB_URL = "postgresql://..."
python backend/scripts/migrate.py verify
python backend/scripts/migrate.py plan
python backend/scripts/migrate.py apply
python backend/scripts/migrate.py status
```

`adopt-existing` is only for a database created before the ledger existed. It
checks the committed schema fingerprint before recording the baseline and does
not execute migration SQL. It refuses partial or unknown schemas.

The runner requires a direct PostgreSQL URL and `psycopg`. API and worker
processes never apply migrations automatically. Production deploys must run the
one-shot migration command before rolling out the pinned API/worker image.
