from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.config import settings
from app.extraction import ExtractionResult

CREATE_DOCUMENTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    filename TEXT NOT NULL,
    status TEXT NOT NULL,
    extraction_mode TEXT NOT NULL DEFAULT 'text',
    extracted_data JSONB,
    anomalies JSONB NOT NULL DEFAULT '[]'::jsonb,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    haiku_equiv_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def init_db() -> None:
    """Ensures the `documents` table exists in Postgres even on an existing pgdata volume."""
    with psycopg.connect(settings.database_url) as conn:
        conn.execute(CREATE_DOCUMENTS_TABLE_SQL)
        conn.commit()


def insert_document(filename: str, result: ExtractionResult) -> dict[str, Any]:
    """
    Inserts an extraction result into the `documents` table and returns the full stored row as a dict.
    `Jsonb(...)` safely serializes Python dicts/lists into Postgres JSONB parameters.
    """
    extracted_dict = result.invoice.model_dump() if result.invoice is not None else None

    with psycopg.connect(settings.database_url, row_factory=dict_row) as conn:
        row = conn.execute(
            """
            INSERT INTO documents (
                filename,
                status,
                extraction_mode,
                extracted_data,
                anomalies,
                model,
                input_tokens,
                output_tokens,
                cost_usd,
                haiku_equiv_cost_usd,
                latency_ms
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING *;
            """,
            (
                filename,
                result.status,
                result.extraction_mode,
                Jsonb(extracted_dict) if extracted_dict is not None else None,
                Jsonb(result.anomalies),
                result.metrics.model,
                result.metrics.input_tokens,
                result.metrics.output_tokens,
                result.metrics.cost_usd,
                result.metrics.haiku_equiv_cost_usd,
                result.metrics.latency_ms,
            ),
        ).fetchone()
        conn.commit()

    assert row is not None
    return dict(row)


def get_document_by_id(doc_id: int) -> dict[str, Any] | None:
    """Fetches a single document row by primary key `id`, or None if not found."""
    with psycopg.connect(settings.database_url, row_factory=dict_row) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE id = %s;",
            (doc_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def list_documents(status: str | None = None) -> list[dict[str, Any]]:
    """Lists documents ordered newest first, optionally filtered by `status` (e.g. 'needs_review')."""
    with psycopg.connect(settings.database_url, row_factory=dict_row) as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM documents WHERE status = %s ORDER BY id DESC;",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM documents ORDER BY id DESC;").fetchall()
    return [dict(r) for r in rows]
