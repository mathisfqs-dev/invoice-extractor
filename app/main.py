from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import anthropic
import psycopg
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.db import get_document_by_id, init_db, insert_document, list_documents
from app.extraction import extract_invoice_from_pdf
from app.llm import ask_llm, stream_ask_llm


class AskRequest(BaseModel):
    question: str = Field(
        ..., min_length=1, description="Question or prompt to send to the LLM"
    )
    system_prompt: str = (
        "You are a concise financial document assistant. Answer clearly."
    )
    max_tokens: int | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # Runs once when the FastAPI process boots: ensures the `documents` table exists in Postgres
    init_db()
    yield


app = FastAPI(title="invoice-extractor", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    with psycopg.connect(settings.database_url) as conn:
        conn.execute("SELECT 1;")
    return {"status": "ok", "db": "connected"}


@app.post("/ask")
def ask_endpoint(req: AskRequest) -> dict[str, Any]:
    try:
        answer, metrics = ask_llm(
            question=req.question,
            system_prompt=req.system_prompt,
            max_tokens=req.max_tokens,
        )
    except anthropic.RateLimitError as exc:
        raise HTTPException(
            status_code=429, detail=f"LLM rate limit exceeded: {exc.message}"
        ) from exc
    except anthropic.APIConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Cannot reach LLM server at {settings.anthropic_base_url}: {exc}",
        ) from exc
    except anthropic.APIStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"LLM upstream error ({exc.status_code}): {exc.message}",
        ) from exc

    return {
        "answer": answer,
        "stop_reason": metrics.stop_reason,
        "truncated": metrics.stop_reason == "max_tokens",
        "usage": {
            "model": metrics.model,
            "input_tokens": metrics.input_tokens,
            "output_tokens": metrics.output_tokens,
            "latency_ms": metrics.latency_ms,
            "cost_usd": metrics.cost_usd,
            "haiku_equiv_cost_usd": metrics.haiku_equiv_cost_usd,
        },
    }


@app.post("/ask/stream")
def ask_stream_endpoint(req: AskRequest) -> StreamingResponse:
    return StreamingResponse(
        stream_ask_llm(
            question=req.question,
            system_prompt=req.system_prompt,
            max_tokens=req.max_tokens,
        ),
        media_type="text/event-stream",
    )


@app.post("/documents")
def upload_and_extract_document(
    verify_tools: bool = Query(
        default=True,
        description="Run external API tool verification (SIREN, VIES, ECB)",
    ),
    file: UploadFile = File(..., description="Invoice PDF file to extract"),
    mode: str = Query(
        default="text",
        pattern="^(text|pdf)$",
        description="'text' (PyMuPDF) or 'pdf' (Base64 PDF)",
    ),
) -> dict[str, Any]:
    filename = file.filename or "uploaded_invoice.pdf"
    pdf_bytes = file.file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty")

    try:
        result = extract_invoice_from_pdf(
            pdf_bytes=pdf_bytes,
            mode=mode,
            verify_tools=verify_tools,
        )
    except anthropic.RateLimitError as exc:
        raise HTTPException(
            status_code=429, detail=f"LLM rate limit exceeded: {exc.message}"
        ) from exc
    except anthropic.APIConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Cannot reach LLM server at {settings.anthropic_base_url}: {exc}",
        ) from exc
    except anthropic.APIStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"LLM upstream error ({exc.status_code}): {exc.message}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Invoice extraction failed: {exc}"
        ) from exc

    stored_doc = insert_document(filename=filename, result=result)
    return stored_doc


@app.get("/documents")
def get_documents(
    status: str | None = Query(
        default=None,
        description="Filter by status: 'valid', 'needs_review', or 'failed'",
    ),
) -> list[dict[str, Any]]:
    return list_documents(status=status)


@app.get("/documents/{doc_id}")
def get_single_document(doc_id: int) -> dict[str, Any]:
    doc = get_document_by_id(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")
    return doc
