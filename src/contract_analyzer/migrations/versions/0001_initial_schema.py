"""Initial schema: tenants, contracts and their terms, webhooks, usage.

Every table that holds tenant data has row-level security keyed on the
app.tenant_id setting, which the application sets per transaction. Child
tables reference (parent id, tenant_id), so a row cannot point at another
tenant's parent. The webhook dispatcher is the only cross-tenant reader, and
it goes through one SECURITY DEFINER function.

Revision ID: 0001
Revises:
Create Date: 2026-11-28
"""

from collections.abc import Sequence
from datetime import datetime

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TENANT_TABLES = (
    "contracts",
    "contract_chunks",
    "extractions",
    "contract_terms",
    "term_corrections",
    "webhook_endpoints",
    "webhook_deliveries",
    "usage_events",
)
TERM_FIELDS = (
    "parties",
    "agreement_date",
    "effective_date",
    "expiration_date",
    "governing_law",
    "auto_renewal",
    "renewal_notice_days",
    "termination_for_convenience",
    "anti_assignment",
    "change_of_control",
    "non_compete",
    "exclusivity",
    "liability_cap",
)


def _created_at() -> sa.Column[datetime]:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def _contract_fk(name: str) -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(
        ["contract_id", "tenant_id"],
        ["contracts.id", "contracts.tenant_id"],
        name=name,
        ondelete="CASCADE",
    )


def upgrade() -> None:
    op.create_table(
        "tenants",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("monthly_budget_usd", sa.Numeric(12, 2), nullable=True),
        _created_at(),
        sa.PrimaryKeyConstraint("id", name="tenants_pkey"),
        sa.CheckConstraint("length(name) BETWEEN 1 AND 200", name="tenants_name_length"),
        sa.CheckConstraint("monthly_budget_usd >= 0", name="tenants_budget_not_negative"),
    )
    op.create_table(
        "api_keys",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("prefix", sa.Text(), nullable=False),
        sa.Column("key_hash", sa.LargeBinary(), nullable=False),
        sa.Column("scopes", postgresql.ARRAY(sa.Text()), nullable=False),
        _created_at(),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="api_keys_pkey"),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name="api_keys_tenant_id_fkey", ondelete="CASCADE"
        ),
        sa.UniqueConstraint("prefix", name="api_keys_prefix_key"),
        sa.CheckConstraint("length(prefix) = 12", name="api_keys_prefix_length"),
        sa.CheckConstraint("length(key_hash) = 32", name="api_keys_hash_is_sha256"),
        sa.CheckConstraint("cardinality(scopes) > 0", name="api_keys_has_scopes"),
    )
    op.create_index("api_keys_by_tenant", "api_keys", ["tenant_id"])

    op.create_table(
        "contracts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("filename", sa.Text(), nullable=False),
        sa.Column("content_type", sa.Text(), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.LargeBinary(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("char_count", sa.Integer(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        _created_at(),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="contracts_pkey"),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name="contracts_tenant_id_fkey", ondelete="CASCADE"
        ),
        sa.UniqueConstraint("tenant_id", "sha256", name="contracts_one_per_file"),
        sa.UniqueConstraint("id", "tenant_id", name="contracts_id_tenant_key"),
        sa.CheckConstraint(
            "status IN ('processing', 'ready', 'failed')", name="contracts_status_known"
        ),
        sa.CheckConstraint("size_bytes > 0", name="contracts_size_positive"),
        sa.CheckConstraint("length(sha256) = 32", name="contracts_sha256_length"),
        sa.CheckConstraint("char_count = length(text)", name="contracts_char_count_matches"),
    )
    op.create_index(
        "contracts_page_by_created",
        "contracts",
        ["tenant_id", sa.literal_column("created_at DESC"), sa.literal_column("id DESC")],
    )

    op.create_table(
        "contract_chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("contract_id", sa.Uuid(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("section", sa.Text(), nullable=True),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="contract_chunks_pkey"),
        _contract_fk("contract_chunks_contract_fkey"),
        sa.UniqueConstraint("contract_id", "ordinal", name="contract_chunks_one_per_position"),
        sa.CheckConstraint(
            "char_start >= 0 AND char_end > char_start", name="contract_chunks_span_valid"
        ),
    )

    op.create_table(
        "extractions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("contract_id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("prompt_version", sa.Text(), nullable=False),
        sa.Column("strategy", sa.Text(), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("cost_usd", sa.Numeric(12, 6), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column(
            "unverified_fields",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column("error", sa.Text(), nullable=True),
        _created_at(),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="extractions_pkey"),
        _contract_fk("extractions_contract_fkey"),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name="extractions_status_known",
        ),
        sa.CheckConstraint(
            "strategy IN ('full_text', 'excerpts')", name="extractions_strategy_known"
        ),
    )
    op.create_index("extractions_by_contract", "extractions", ["contract_id", "created_at"])

    op.create_table(
        "contract_terms",
        sa.Column("contract_id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("extraction_id", sa.Uuid(), nullable=False),
        sa.Column("parties", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("agreement_date", sa.Date(), nullable=True),
        sa.Column("effective_date", sa.Date(), nullable=True),
        sa.Column("expiration_date", sa.Date(), nullable=True),
        sa.Column("governing_law", sa.Text(), nullable=True),
        sa.Column("auto_renewal", sa.Boolean(), nullable=True),
        sa.Column("renewal_notice_days", sa.Integer(), nullable=True),
        sa.Column("termination_for_convenience", sa.Boolean(), nullable=True),
        sa.Column("anti_assignment", sa.Boolean(), nullable=True),
        sa.Column("change_of_control", sa.Boolean(), nullable=True),
        sa.Column("non_compete", sa.Boolean(), nullable=True),
        sa.Column("exclusivity", sa.Boolean(), nullable=True),
        sa.Column("liability_cap", sa.Boolean(), nullable=True),
        sa.Column("evidence", postgresql.JSONB(), nullable=False),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("contract_id", name="contract_terms_pkey"),
        _contract_fk("contract_terms_contract_fkey"),
        sa.ForeignKeyConstraint(
            ["extraction_id"],
            ["extractions.id"],
            name="contract_terms_extraction_id_fkey",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("renewal_notice_days >= 0", name="contract_terms_notice_not_negative"),
    )
    op.create_index(
        "contract_terms_by_expiration", "contract_terms", ["tenant_id", "expiration_date"]
    )
    op.create_index("contract_terms_extraction_id_idx", "contract_terms", ["extraction_id"])

    op.create_table(
        "term_corrections",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("contract_id", sa.Uuid(), nullable=False),
        sa.Column("field", sa.Text(), nullable=False),
        sa.Column("value", postgresql.JSONB(), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        _created_at(),
        sa.PrimaryKeyConstraint("id", name="term_corrections_pkey"),
        _contract_fk("term_corrections_contract_fkey"),
        sa.CheckConstraint(
            "field IN (" + ", ".join(f"'{name}'" for name in TERM_FIELDS) + ")",
            name="term_corrections_field_known",
        ),
    )
    op.create_index("term_corrections_by_contract", "term_corrections", ["contract_id"])

    op.create_table(
        "webhook_endpoints",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("events", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("secret_ciphertext", sa.LargeBinary(), nullable=False),
        _created_at(),
        sa.PrimaryKeyConstraint("id", name="webhook_endpoints_pkey"),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="webhook_endpoints_tenant_id_fkey",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("id", "tenant_id", name="webhook_endpoints_id_tenant_key"),
        sa.CheckConstraint("length(url) <= 2000", name="webhook_endpoints_url_length"),
        sa.CheckConstraint("cardinality(events) > 0", name="webhook_endpoints_has_events"),
    )
    op.create_index("webhook_endpoints_by_tenant", "webhook_endpoints", ["tenant_id"])

    op.create_table(
        "webhook_deliveries",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("endpoint_id", sa.Uuid(), nullable=False),
        sa.Column("event_id", sa.Uuid(), nullable=False),
        sa.Column("event_type", sa.Text(), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column(
            "next_attempt_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("last_status_code", sa.Integer(), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        _created_at(),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="webhook_deliveries_pkey"),
        sa.ForeignKeyConstraint(
            ["endpoint_id", "tenant_id"],
            ["webhook_endpoints.id", "webhook_endpoints.tenant_id"],
            name="webhook_deliveries_endpoint_fkey",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("endpoint_id", "event_id", name="webhook_deliveries_once_per_endpoint"),
        sa.CheckConstraint(
            "status IN ('pending', 'delivered', 'failed')", name="webhook_deliveries_status_known"
        ),
        sa.CheckConstraint("attempts >= 0", name="webhook_deliveries_attempts_not_negative"),
    )
    op.create_index(
        "webhook_deliveries_due",
        "webhook_deliveries",
        ["next_attempt_at"],
        postgresql_where=sa.text("status = 'pending'"),
    )

    op.create_table(
        "usage_events",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("cost_usd", sa.Numeric(12, 6), nullable=True),
        _created_at(),
        sa.PrimaryKeyConstraint("id", name="usage_events_pkey"),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name="usage_events_tenant_id_fkey", ondelete="CASCADE"
        ),
        sa.CheckConstraint(
            "kind IN ('extraction', 'question', 'embedding')", name="usage_events_kind_known"
        ),
        sa.CheckConstraint(
            "input_tokens >= 0 AND output_tokens >= 0", name="usage_events_tokens_not_negative"
        ),
    )
    op.create_index("usage_events_by_tenant_time", "usage_events", ["tenant_id", "created_at"])

    op.execute(
        """
        CREATE FUNCTION app_current_tenant() RETURNS uuid
        LANGUAGE sql STABLE
        AS $$ SELECT NULLIF(current_setting('app.tenant_id', true), '')::uuid $$
        """
    )
    for table in TENANT_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY {table}_tenant_isolation ON {table} "
            "USING (tenant_id = app_current_tenant()) "
            "WITH CHECK (tenant_id = app_current_tenant())"
        )

    op.execute(
        """
        CREATE FUNCTION claim_due_webhook_deliveries(batch_size integer, lease interval)
        RETURNS TABLE (id uuid, tenant_id uuid)
        LANGUAGE sql SECURITY DEFINER
        SET search_path = pg_catalog, public
        AS $$
            UPDATE webhook_deliveries AS d
            SET next_attempt_at = now() + lease
            WHERE d.id IN (
                SELECT due.id FROM webhook_deliveries AS due
                WHERE due.status = 'pending' AND due.next_attempt_at <= now()
                ORDER BY due.next_attempt_at
                LIMIT batch_size
                FOR UPDATE SKIP LOCKED
            )
            RETURNING d.id, d.tenant_id
        $$
        """
    )
    op.execute("REVOKE ALL ON FUNCTION claim_due_webhook_deliveries(integer, interval) FROM PUBLIC")


def downgrade() -> None:
    op.execute("DROP FUNCTION claim_due_webhook_deliveries(integer, interval)")
    for table in reversed(TENANT_TABLES):
        op.drop_table(table)
    op.execute("DROP FUNCTION app_current_tenant()")
    op.drop_table("api_keys")
    op.drop_table("tenants")
