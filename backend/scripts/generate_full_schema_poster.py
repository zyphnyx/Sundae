from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs" / "architecture" / "sundae-relational-database-schema.html"


@dataclass(frozen=True)
class Column:
    name: str
    sql_type: str
    chips: tuple[str, ...] = ()


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    notes: tuple[str, ...] = ()
    focal: bool = False
    label: str = "TABLE"


@dataclass(frozen=True)
class Placement:
    table: Table
    x: int
    y: int


@dataclass(frozen=True)
class Relationship:
    source_table: str
    source_column: str
    target_table: str
    target_column: str
    action: str
    composite: bool = False


def c(name: str, sql_type: str, *chips: str) -> Column:
    return Column(name, sql_type, tuple(chips))


tables = {
    "organizations": Table("public.organizations", (
        c("id", "uuid", "PK"), c("name", "text", "NN"), c("slug", "text", "UQ", "NN"),
        c("created_at", "timestamptz", "NN"), c("updated_at", "timestamptz", "NN"),
        c("status", "text", "NN"), c("deletion_requested_by", "uuid", "FK"), c("logo_url", "text"),
    ), ("organizations_slug_key · UNIQUE", "organizations_status_check · CHECK")),
    "users": Table("public.users", (
        c("id", "uuid", "PK"), c("organization_id", "uuid", "FK", "NN"),
        c("email", "text", "UQ", "NN"), c("full_name", "text"), c("role", "text", "NN"),
        c("created_at", "timestamptz", "NN"),
    ), ("idx_users_org_id", "legacy compatibility relation")),
    "user_profiles": Table("public.user_profiles", (
        c("id", "uuid", "PK", "FK"), c("organization_id", "uuid", "FK"), c("email", "text", "NN"),
        c("role", "text", "NN"), c("is_approved", "boolean", "NN"), c("created_at", "timestamptz", "NN"),
        c("first_name", "text"), c("last_name", "text"), c("avatar_url", "text"),
        c("approved_by", "uuid", "FK"), c("approved_at", "timestamptz"),
    ), ("idx_user_profiles_org_id", "idx_user_profiles_approved_by · partial")),
    "org_members": Table("public.org_members", (
        c("id", "uuid", "PK"), c("user_id", "uuid", "FK", "NN"),
        c("organization_id", "uuid", "FK", "NN"), c("org_role", "text", "NN"),
        c("joined_at", "timestamptz", "NN"),
    ), ("UNIQUE · user_id + organization_id", "idx_org_members_user_id", "idx_org_members_org_id")),
    "org_invitations": Table("public.org_invitations", (
        c("id", "uuid", "PK"), c("organization_id", "uuid", "FK", "NN"),
        c("invited_email", "text", "NN"), c("invited_by", "uuid", "NN"),
        c("status", "text", "NN"), c("created_at", "timestamptz", "NN"),
    ), ("UNIQUE · organization_id + invited_email", "idx_invitations_email", "idx_invitations_org")),
    "bots": Table("public.bots", (
        c("id", "uuid", "PK"), c("organization_id", "uuid", "FK", "NN"), c("name", "text", "NN"),
        c("description", "text"), c("system_prompt", "text"), c("is_active", "boolean", "NN"),
        c("created_at", "timestamptz", "NN"), c("updated_at", "timestamptz", "NN"),
        c("line_access_token", "text"), c("is_web_enabled", "boolean", "NN"),
        c("visibility", "text", "NN"), c("visible_to", "uuid[]", "NN"), c("visibility_label", "text"),
    ), ("idx_bots_org_id", "idx_bots_visible_to · GIN", "idx_bots_unique_name_per_org", "bots_id_organization_key · UNIQUE")),
    "org_access_groups": Table("public.org_access_groups", (
        c("id", "uuid", "PK"), c("organization_id", "uuid", "FK", "NN"), c("name", "text", "NN"),
        c("description", "text"), c("created_by", "uuid", "FK"), c("created_at", "timestamptz", "NN"),
        c("updated_at", "timestamptz", "NN"),
    ), ("org_access_groups_id_org_key · UNIQUE", "idx_org_access_groups_unique_name", "idx_org_access_groups_org")),
    "org_access_group_members": Table("public.org_access_group_members", (
        c("group_id", "uuid", "PK", "FK", "NN"), c("organization_id", "uuid", "FK", "NN"),
        c("user_id", "uuid", "PK", "FK", "NN"), c("added_at", "timestamptz", "NN"),
    ), ("PK · group_id + user_id", "idx_org_access_group_members_user")),
    "bot_access_groups": Table("public.bot_access_groups", (
        c("bot_id", "uuid", "PK", "FK", "NN"), c("group_id", "uuid", "PK", "FK", "NN"),
        c("organization_id", "uuid", "FK", "NN"), c("assigned_at", "timestamptz", "NN"),
    ), ("PK · bot_id + group_id", "idx_bot_access_groups_group")),
    "documents": Table("public.documents", (
        c("id", "uuid", "PK"), c("organization_id", "uuid", "FK", "NN"), c("name", "text", "NN"),
        c("file_path", "text"), c("file_size_bytes", "bigint"), c("mime_type", "text"),
        c("status", "text", "NN"), c("created_at", "timestamptz", "NN"), c("bot_ids", "uuid[]", "NN"),
        c("uploaded_by", "uuid", "FK"), c("tags", "text[]", "NN"), c("processing_stage", "text", "NN"),
        c("progress_percent", "integer", "NN"), c("error_code", "text"), c("error_message", "text"),
        c("processing_started_at", "timestamptz"), c("processing_finished_at", "timestamptz"),
        c("ingestion_claim_owner", "uuid"), c("ingestion_lease_expires_at", "timestamptz"),
        c("ingestion_attempt_count", "integer", "NN"), c("processing_ingestion_run_id", "uuid"),
        c("active_ingestion_run_id", "uuid"), c("parser_name", "text"), c("parser_version", "text"),
        c("page_count", "integer"), c("failed_pages", "integer[]", "NN"), c("text_char_count", "integer"),
        c("extraction_profile", "jsonb", "NN"), c("processing_detail", "jsonb", "NN"),
        c("processing_updated_at", "timestamptz"), c("queued_at", "timestamptz", "NN"),
        c("ingestion_last_heartbeat_at", "timestamptz"),
    ), ("idx_documents_org_id", "idx_documents_bot_ids · GIN", "idx_documents_tags · GIN",
        "idx_documents_unfinished_ingestion · partial", "idx_documents_ingestion_claim_fifo · partial",
        "idx_documents_ingestion_capacity_org · partial", "uq_documents_id_organization · UNIQUE")),
    "ingestion_workers": Table("public.ingestion_workers", (
        c("worker_id", "uuid", "PK"), c("instance_name", "text", "NN"), c("started_at", "timestamptz", "NN"),
        c("last_seen_at", "timestamptz", "NN"), c("status", "text", "NN"),
        c("concurrency_limit", "integer", "NN"), c("active_jobs", "integer", "NN"),
        c("device", "text", "NN"), c("version", "text"), c("build_sha", "text"),
    ), ("idx_ingestion_workers_last_seen",)),
    "document_ingestion_attempts": Table("public.document_ingestion_attempts", (
        c("ingestion_run_id", "uuid", "PK"), c("document_id", "uuid", "FK", "NN"),
        c("organization_id", "uuid", "FK", "NN"), c("worker_id", "uuid", "NN"),
        c("attempt_number", "integer", "NN"), c("queued_at", "timestamptz", "NN"),
        c("started_at", "timestamptz", "NN"), c("finished_at", "timestamptz"),
        c("outcome", "text", "NN"), c("error_code", "text"), c("device_profile", "text"),
        c("page_count", "integer"), c("chunk_count", "integer"), c("parent_chunk_count", "integer"),
        c("child_chunk_count", "integer"), c("stage_durations", "jsonb", "NN"),
    ), ("idx_document_ingestion_attempts_document", "idx_document_ingestion_attempts_recent_outcome · partial",
        "idx_document_ingestion_attempts_org_outcome_recent · partial")),
    "document_parent_chunks": Table("public.document_parent_chunks", (
        c("id", "uuid", "PK"), c("document_id", "uuid", "FK", "NN"), c("organization_id", "uuid", "FK", "NN"),
        c("chunk_index", "integer", "NN"), c("text", "text", "NN"), c("char_count", "integer generated"),
        c("created_at", "timestamptz", "NN"), c("page_start", "integer"), c("page_end", "integer"),
        c("ingestion_run_id", "uuid", "NN"),
    ), ("idx_parent_chunks_org_id", "idx_parent_chunks_doc_id", "uq_parent_chunks_document_run_index",
        "uq_parent_chunks_identity_run", "idx_parent_chunks_document_active_run")),
    "document_child_chunks": Table("public.document_child_chunks", (
        c("id", "uuid", "PK"), c("parent_id", "uuid", "FK", "NN"), c("document_id", "uuid", "FK", "NN"),
        c("organization_id", "uuid", "FK", "NN"), c("chunk_index", "integer", "NN"), c("text", "text", "NN"),
        c("embedding", "vector(1024)"), c("created_at", "timestamptz", "NN"), c("page_start", "integer"),
        c("page_end", "integer"), c("ingestion_run_id", "uuid", "NN"),
    ), ("idx_child_chunks_org_id", "idx_child_chunks_parent_id", "idx_child_chunks_doc_id",
        "uq_child_chunks_parent_run_index", "idx_child_chunks_document_active_run",
        "idx_child_chunks_embedding · HNSW cosine", "idx_child_chunks_text_fts + text_trgm"), focal=True),
    "chat_sessions": Table("public.chat_sessions", (
        c("id", "uuid", "PK"), c("organization_id", "uuid", "FK", "NN"), c("bot_id", "uuid", "FK"),
        c("channel", "text", "NN"), c("external_user_id", "text"), c("started_at", "timestamptz", "NN"),
        c("last_message_at", "timestamptz", "NN"), c("status", "text", "NN"),
        c("platform_source", "text"), c("platform_user_id", "text"),
    ), ("idx_chat_sessions_org_id",)),
    "chat_messages": Table("public.chat_messages", (
        c("id", "uuid", "PK"), c("session_id", "uuid", "FK", "NN"),
        c("organization_id", "uuid", "FK", "NN"), c("role", "text", "NN"),
        c("content", "text", "NN"), c("metadata", "jsonb"), c("created_at", "timestamptz", "NN"),
    ), ("idx_chat_messages_session_id", "idx_chat_messages_org_id")),
}


placements = (
    Placement(tables["organizations"], 160, 160), Placement(tables["users"], 2720, 160),
    Placement(tables["user_profiles"], 160, 560), Placement(tables["org_members"], 2720, 560),
    Placement(tables["org_invitations"], 160, 1052),
    Placement(tables["bots"], 160, 1600), Placement(tables["org_access_groups"], 2720, 1600),
    Placement(tables["org_access_group_members"], 160, 2160), Placement(tables["bot_access_groups"], 2720, 2160),
    Placement(tables["documents"], 160, 2652), Placement(tables["ingestion_workers"], 2720, 2652),
    Placement(tables["document_ingestion_attempts"], 160, 3764),
    Placement(tables["document_parent_chunks"], 2720, 3764),
    Placement(tables["document_child_chunks"], 160, 4404),
    Placement(tables["chat_sessions"], 160, 5232), Placement(tables["chat_messages"], 2720, 5232),
)


foreign_keys = (
    "organizations.deletion_requested_by → auth.users.id · NO ACTION",
    "users.organization_id → organizations.id · ON DELETE CASCADE",
    "user_profiles.id → auth.users.id · ON DELETE CASCADE",
    "user_profiles.organization_id → organizations.id · ON DELETE SET NULL",
    "user_profiles.approved_by → user_profiles.id · NO ACTION",
    "org_members.user_id → auth.users.id · ON DELETE CASCADE",
    "org_members.organization_id → organizations.id · ON DELETE CASCADE",
    "org_invitations.organization_id → organizations.id · ON DELETE CASCADE",
    "bots.organization_id → organizations.id · ON DELETE CASCADE",
    "documents.organization_id → organizations.id · ON DELETE CASCADE",
    "documents.uploaded_by → user_profiles.id · NO ACTION",
    "document_parent_chunks.document_id → documents.id · ON DELETE CASCADE",
    "document_parent_chunks.organization_id → organizations.id · ON DELETE CASCADE",
    "parent(document_id, organization_id) → documents(id, organization_id) · CASCADE",
    "document_child_chunks.parent_id → document_parent_chunks.id · CASCADE",
    "document_child_chunks.document_id → documents.id · ON DELETE CASCADE",
    "document_child_chunks.organization_id → organizations.id · ON DELETE CASCADE",
    "child(parent_id, document_id, organization_id, ingestion_run_id) → parent(...) · CASCADE",
    "chat_sessions.organization_id → organizations.id · ON DELETE CASCADE",
    "chat_sessions.bot_id → bots.id · ON DELETE SET NULL",
    "chat_messages.session_id → chat_sessions.id · ON DELETE CASCADE",
    "chat_messages.organization_id → organizations.id · ON DELETE CASCADE",
    "org_access_groups.organization_id → organizations.id · ON DELETE CASCADE",
    "org_access_groups.created_by → auth.users.id · ON DELETE SET NULL",
    "org_access_group_members(group_id, organization_id) → org_access_groups(id, organization_id) · CASCADE",
    "org_access_group_members(user_id, organization_id) → org_members(user_id, organization_id) · CASCADE",
    "bot_access_groups(bot_id, organization_id) → bots(id, organization_id) · CASCADE",
    "bot_access_groups(group_id, organization_id) → org_access_groups(id, organization_id) · CASCADE",
    "document_ingestion_attempts(document_id, organization_id) → documents(id, organization_id) · CASCADE",
)


relationships = (
    Relationship("organizations", "deletion_requested_by", "auth.users", "id", "NO ACTION"),
    Relationship("users", "organization_id", "organizations", "id", "CASCADE"),
    Relationship("user_profiles", "id", "auth.users", "id", "CASCADE"),
    Relationship("user_profiles", "organization_id", "organizations", "id", "SET NULL"),
    Relationship("user_profiles", "approved_by", "user_profiles", "id", "NO ACTION"),
    Relationship("org_members", "user_id", "auth.users", "id", "CASCADE"),
    Relationship("org_members", "organization_id", "organizations", "id", "CASCADE"),
    Relationship("org_invitations", "organization_id", "organizations", "id", "CASCADE"),
    Relationship("bots", "organization_id", "organizations", "id", "CASCADE"),
    Relationship("documents", "organization_id", "organizations", "id", "CASCADE"),
    Relationship("documents", "uploaded_by", "user_profiles", "id", "NO ACTION"),
    Relationship("document_parent_chunks", "document_id", "documents", "id", "CASCADE"),
    Relationship("document_parent_chunks", "organization_id", "organizations", "id", "CASCADE"),
    Relationship("document_parent_chunks", "document_id", "documents", "id", "CASCADE", True),
    Relationship("document_child_chunks", "parent_id", "document_parent_chunks", "id", "CASCADE"),
    Relationship("document_child_chunks", "document_id", "documents", "id", "CASCADE"),
    Relationship("document_child_chunks", "organization_id", "organizations", "id", "CASCADE"),
    Relationship("document_child_chunks", "parent_id", "document_parent_chunks", "id", "CASCADE", True),
    Relationship("chat_sessions", "organization_id", "organizations", "id", "CASCADE"),
    Relationship("chat_sessions", "bot_id", "bots", "id", "SET NULL"),
    Relationship("chat_messages", "session_id", "chat_sessions", "id", "CASCADE"),
    Relationship("chat_messages", "organization_id", "organizations", "id", "CASCADE"),
    Relationship("org_access_groups", "organization_id", "organizations", "id", "CASCADE"),
    Relationship("org_access_groups", "created_by", "auth.users", "id", "SET NULL"),
    Relationship("org_access_group_members", "group_id", "org_access_groups", "id", "CASCADE", True),
    Relationship("org_access_group_members", "user_id", "org_members", "user_id", "CASCADE", True),
    Relationship("bot_access_groups", "bot_id", "bots", "id", "CASCADE", True),
    Relationship("bot_access_groups", "group_id", "org_access_groups", "id", "CASCADE", True),
    Relationship("document_ingestion_attempts", "document_id", "documents", "id", "CASCADE", True),
)


WIDTH = 5200
HEIGHT = 5840
TABLE_W = 560
HEADER_H = 32
ROW_H = 24
NOTE_H = 24
REF_PORT_W = 720
REF_PORT_H = 16
REF_PORT_GAP = 840
REF_PORT_DUPLICATE_GAP = 760


def table_height(table: Table) -> int:
    return HEADER_H + len(table.columns) * ROW_H + (len(table.notes) + 1) * NOTE_H


placement_by_name = {p.table.name.removeprefix("public."): p for p in placements}


def row_center(table_key: str, column: str) -> tuple[int, int, int, int]:
    p = placement_by_name[table_key]
    idx = next(i for i, col in enumerate(p.table.columns) if col.name == column)
    y = p.y + HEADER_H + idx * ROW_H + ROW_H // 2
    return p.x, y, p.x + TABLE_W, y


def target_text(rel: Relationship, idx: int) -> str:
    composite_targets = {
        14: "public.documents(id, organization_id)",
        18: "public.document_parent_chunks(id, document_id, organization_id, ingestion_run_id)",
        25: "public.org_access_groups(id, organization_id)",
        26: "public.org_members(user_id, organization_id)",
        27: "public.bots(id, organization_id)",
        28: "public.org_access_groups(id, organization_id)",
        29: "public.documents(id, organization_id)",
    }
    if idx in composite_targets:
        return composite_targets[idx]
    prefix = "" if rel.target_table == "auth.users" else "public."
    return f"{prefix}{rel.target_table}.{rel.target_column}"


def relationship_geometry(rel: Relationship, idx: int) -> tuple[int, int, int, int]:
    _, source_y, source_right, _ = row_center(rel.source_table, rel.source_column)
    siblings = [
        (position, item)
        for position, item in enumerate(relationships, start=1)
        if item.source_table == rel.source_table and item.source_column == rel.source_column
    ]
    sibling_position = next(position for position, (global_idx, _) in enumerate(siblings) if global_idx == idx)
    offsets = {1: (0,), 2: (-8, 8), 3: (-8, 0, 8)}[len(siblings)]
    attach_y = source_y + offsets[sibling_position]
    port_x = placement_by_name[rel.source_table].x + REF_PORT_GAP
    if sibling_position:
        port_x += REF_PORT_DUPLICATE_GAP * sibling_position
    return source_right, attach_y, port_x, attach_y


def render_relationship(rel: Relationship, idx: int) -> tuple[str, str, str]:
    source_x, source_y, port_x, port_y = relationship_geometry(rel, idx)
    action_class = rel.action.lower().replace(" ", "-")
    composite_class = " composite" if rel.composite else ""
    line = (
        f'<path class="relation {action_class}{composite_class}" data-rel="{idx:02d}" '
        f'd="M {source_x} {source_y} H {port_x}" marker-end="url(#poster-arrow-link)"/>'
    )
    label_x = (source_x + port_x) // 2 - 48
    label_y = source_y - 20
    label = (
        f'<rect class="rel-label-mask" x="{label_x}" y="{label_y}" width="96" height="12" rx="2"/>'
        f'<text class="rel-label" x="{label_x + 48}" y="{label_y + 8}">{idx:02d} {escape(rel.action)}</text>'
    )
    port_top = port_y - REF_PORT_H // 2
    port = (
        f'<rect class="ref-port" x="{port_x}" y="{port_top}" width="{REF_PORT_W}" height="{REF_PORT_H}" rx="4"/>'
        f'<rect class="ref-tag" x="{port_x + 8}" y="{port_top + 2}" width="28" height="12" rx="2"/>'
        f'<text class="ref-tag-text" x="{port_x + 22}" y="{port_top + 11}">REF</text>'
        f'<text class="ref-text" x="{port_x + 44}" y="{port_top + 12}">{escape(target_text(rel, idx))}</text>'
    )
    return line, label, port


def chip(x: int, y: int, text: str) -> str:
    return (
        f'<rect class="chip" x="{x}" y="{y}" width="20" height="12" rx="2"/>'
        f'<text class="chip-text" x="{x + 10}" y="{y + 9}">{escape(text)}</text>'
    )


def render_table(p: Placement) -> str:
    table, x, y = p.table, p.x, p.y
    h = table_height(table)
    header_class = "table-head focal-head" if table.focal else "table-head"
    parts = [
        f'<g aria-label="{escape(table.name)}">',
        f'<rect class="table" x="{x}" y="{y}" width="{TABLE_W}" height="{h}" rx="6"/>',
        f'<rect class="{header_class}" x="{x}" y="{y}" width="{TABLE_W}" height="{HEADER_H}" rx="6"/>',
        f'<rect class="{header_class}" x="{x}" y="{y + 24}" width="{TABLE_W}" height="8"/>',
        f'<line class="rule" x1="{x}" y1="{y + HEADER_H}" x2="{x + TABLE_W}" y2="{y + HEADER_H}"/>',
        f'<text class="table-name" x="{x + 12}" y="{y + 21}">{escape(table.name)}</text>',
        f'<rect class="table-tag" x="{x + TABLE_W - 52}" y="{y + 10}" width="40" height="12" rx="2"/>',
        f'<text class="table-tag-text" x="{x + TABLE_W - 32}" y="{y + 19}">{table.label}</text>',
    ]
    for idx, col in enumerate(table.columns):
        row_y = y + HEADER_H + idx * ROW_H
        if idx % 2 == 0:
            parts.append(f'<rect class="row-alt" x="{x}" y="{row_y}" width="{TABLE_W}" height="{ROW_H}"/>')
        parts.append(f'<text class="column" x="{x + 12}" y="{row_y + 16}">{escape(col.name)}</text>')
        chip_x = x + 300
        for item in col.chips:
            parts.append(chip(chip_x, row_y + 6, item))
            chip_x += 24
        parts.append(f'<text class="sql-type" x="{x + TABLE_W - 12}" y="{row_y + 16}">{escape(col.sql_type)}</text>')
    note_y = y + HEADER_H + len(table.columns) * ROW_H
    parts.append(f'<line class="rule" x1="{x}" y1="{note_y}" x2="{x + TABLE_W}" y2="{note_y}"/>')
    parts.append(f'<text class="note-label" x="{x + 12}" y="{note_y + 16}">INDEXES / CONSTRAINTS</text>')
    for idx, note in enumerate(table.notes):
        parts.append(f'<text class="note" x="{x + 12}" y="{note_y + 16 + (idx + 1) * NOTE_H}">{escape(note)}</text>')
    parts.append('</g>')
    return "".join(parts)


def zone(x: int, y: int, w: int, h: int, label: str, sublabel: str) -> str:
    return (
        f'<rect class="zone" x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/>'
        f'<text class="zone-label" x="{x + 16}" y="{y + 28}">{escape(label)}</text>'
        f'<text class="zone-sub" x="{x + 16}" y="{y + 48}">{escape(sublabel)}</text>'
    )


svg_parts = [
    f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="sundae-relational-database-schema-title sundae-relational-database-schema-desc">',
    '<title id="sundae-relational-database-schema-title">Sundae complete relational database schema</title>',
    '<desc id="sundae-relational-database-schema-desc">Large physical PostgreSQL relational schema showing all sixteen public tables, every column and SQL type, and twenty-nine numbered child-to-parent foreign-key connectors.</desc>',
    '<defs><marker id="poster-arrow" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0,8 3,0 6" fill="#555859"/></marker><marker id="poster-arrow-accent" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0,8 3,0 6" fill="#715800"/></marker><marker id="poster-arrow-link" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0,8 3,0 6" fill="#715800"/></marker></defs>',
    f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#f7f7f7"/>',
    zone(40, 72, 5120, 1400, "IDENTITY & TENANCY", "organizations · users · profiles · membership · invitations"),
    zone(40, 1512, 5120, 1008, "BOT ACCESS", "bot configuration · reusable access groups · group membership"),
    zone(40, 2560, 5120, 2500, "KNOWLEDGE & INGESTION", "durable queue · workers · attempt lineage · parent context · vector children"),
    zone(40, 5100, 5120, 500, "UNIFIED INBOX", "multi-channel sessions · message history"),
]

# Relationship strokes render first so table cards and column text remain legible above them.
relationship_art = [render_relationship(rel, idx) for idx, rel in enumerate(relationships, start=1)]
svg_parts.extend(line for line, _, _ in relationship_art)
svg_parts.extend(render_table(p) for p in placements)

# Local reference ports are aliases of the canonical table rows, not duplicate physical tables.
svg_parts.extend(port for _, _, port in relationship_art)
svg_parts.extend(label for _, label, _ in relationship_art)

svg_parts.extend([
    '<line class="footer-rule" x1="40" y1="5760" x2="5160" y2="5760"/>',
    '<text class="legend-label" x="40" y="5792">LEGEND</text>',
    '<rect class="chip" x="132" y="5780" width="20" height="12" rx="2"/><text class="chip-text" x="142" y="5789">PK</text><text class="legend" x="164" y="5792">primary key</text>',
    '<rect class="chip" x="280" y="5780" width="20" height="12" rx="2"/><text class="chip-text" x="290" y="5789">FK</text><text class="legend" x="312" y="5792">foreign key</text>',
    '<rect class="chip" x="428" y="5780" width="20" height="12" rx="2"/><text class="chip-text" x="438" y="5789">UQ</text><text class="legend" x="460" y="5792">unique</text>',
    '<rect class="chip" x="552" y="5780" width="20" height="12" rx="2"/><text class="chip-text" x="562" y="5789">NN</text><text class="legend" x="584" y="5792">not null</text>',
    '<text class="legend" x="760" y="5792">FK → REF target port · solid CASCADE · dashed SET NULL · dotted NO ACTION · heavier COMPOSITE</text>',
    '<text class="legend" x="2520" y="5792">REF ports are local aliases of canonical table keys; they prevent crossovers and do not represent extra tables.</text>',
    '</svg>',
])

html = f'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Sundae complete relational database schema</title>
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    *,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
    :root{{--paper:#f7f7f7;--paper2:#fff;--ink:#212529;--muted:#555859;--soft:#686c70;--rule:rgba(33,37,41,.12);--accent:#f8d247;--accent-tint:rgba(248,210,71,.14);--link:#715800;--sans:'Geist',system-ui,sans-serif;--serif:'Instrument Serif',Georgia,serif;--mono:'Geist Mono',ui-monospace,monospace}}
    body{{background:var(--paper);color:var(--ink);font-family:var(--sans);padding:40px 32px}}
    main{{width:100%;margin:auto}}.eyebrow{{color:var(--link);font:600 12px/1 var(--mono);letter-spacing:.16em;text-transform:uppercase;margin-bottom:8px}}
    h1{{font:400 44px/1.04 var(--serif);letter-spacing:-.03em;margin-bottom:12px}}.dek{{max-width:1120px;color:var(--muted);font-size:14px;line-height:1.6;margin-bottom:24px}}
    .viewport{{overflow:auto;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);background:var(--paper)}}
    svg{{display:block;width:5200px;height:5840px;max-width:none}}.zone{{fill:rgba(255,255,255,.46);stroke:rgba(33,37,41,.20);stroke-width:1;stroke-dasharray:4 4}}
    .zone-label{{fill:var(--ink);font:600 12px var(--mono);letter-spacing:.14em}}.zone-sub{{fill:var(--muted);font:400 9px var(--mono)}}
    .table{{fill:var(--paper2);stroke:var(--ink);stroke-width:1}}.table-head{{fill:rgba(33,37,41,.04)}}.focal-head{{fill:var(--accent-tint)}}.rule{{stroke:var(--rule);stroke-width:1}}.row-alt{{fill:rgba(33,37,41,.02)}}
    .table-name{{fill:var(--ink);font:600 12px var(--sans)}}.table-tag{{fill:none;stroke:rgba(33,37,41,.40);stroke-width:.8}}.table-tag-text{{fill:var(--ink);opacity:.78;font:500 8px var(--mono);text-anchor:middle}}
    .column{{fill:var(--ink);font:400 11px var(--sans)}}.sql-type{{fill:var(--muted);font:400 8px var(--mono);text-anchor:end}}.chip{{fill:none;stroke:rgba(33,37,41,.38);stroke-width:.8}}.chip-text{{fill:var(--ink);opacity:.78;font:500 8px var(--mono);text-anchor:middle}}
    .note-label{{fill:var(--muted);font:500 8px var(--mono);letter-spacing:.12em}}.note{{fill:var(--muted);font:400 8px var(--mono)}}
    .relation{{fill:none;stroke:var(--link);stroke-width:1.2;opacity:.72;stroke-linecap:round}}.relation.set-null{{stroke-dasharray:8 4}}.relation.no-action{{stroke-dasharray:4 4}}.relation.composite{{stroke-width:2.4;opacity:.82}}.rel-label-mask{{fill:var(--paper)}}.rel-label{{fill:var(--link);font:600 8px var(--mono);text-anchor:middle}}.ref-port{{fill:var(--paper2);stroke:rgba(113,88,0,.56);stroke-width:.8}}.ref-tag{{fill:var(--accent-tint);stroke:rgba(113,88,0,.48);stroke-width:.8}}.ref-tag-text{{fill:var(--link);font:600 8px var(--mono);text-anchor:middle}}.ref-text{{fill:var(--ink);font:500 8px var(--mono)}}.footer-rule{{stroke:var(--rule);stroke-width:1}}.legend-label{{fill:var(--muted);font:500 8px var(--mono);letter-spacing:.16em}}.legend{{fill:var(--muted);font:400 9px var(--sans)}}
    footer{{color:var(--muted);font:400 10px/1.6 var(--mono);padding-top:12px}}
  </style>
</head>
<body>
<main>
  <p class="eyebrow">Relational database · faithful engineer poster</p>
  <h1>Sundae complete relational schema — clean routes</h1>
  <p class="dek">A large relationship-module canvas with every public table and every column. Each FK leaves its exact source row on a short, independent horizontal route to a local REF port naming the referenced key. REF ports are aliases of the canonical table rows—not duplicate physical tables—used so no relationship crosses another table or connector.</p>
  <div class="viewport">{''.join(svg_parts)}</div>
  <footer>Source: backend/migrations/clean_bootstrap_manifest.json and its ordered SQL sources through parent-aware retrieval. All columns are preserved; indexes are curated to the operationally significant set.</footer>
</main>
</body>
</html>
'''

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(html, encoding="utf-8")
print(OUTPUT)
print(f"tables={len(tables)} columns={sum(len(t.columns) for t in tables.values())} foreign_keys={len(foreign_keys)} connectors={len(relationships)}")
