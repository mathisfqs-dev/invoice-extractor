import base64
import json
import logging
import re
import time
from dataclasses import dataclass
from enum import StrEnum

import fitz  # PyMuPDF
from pydantic import ValidationError

from app.config import settings
from app.llm import LLMCallMetrics, client, compute_cost_usd
from app.schemas import Invoice, validate_invoice_business_rules
from app.tools import verify_invoice_with_tools

logger = logging.getLogger("invoice_extractor.extraction")

EXTRACTION_SYSTEM_PROMPT = """You are an expert French accounting document extractor.
Extract the invoice data accurately into the requested JSON schema.
Rules:
- Format all dates strictly as YYYY-MM-DD.
- Strip all spaces from vendor_siren (must be 9 digits, e.g. "552081317") and vendor_vat_number (e.g. "FR12552081317").
- Extract every line item from the invoice table into `lines`.
- Copy exact numbers from the document; do not invent missing fields (use null if absent).
/no_think"""


class DocumentStatus(StrEnum):
    VALID = "valid"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


@dataclass
class ExtractionResult:
    """Complete output of the extraction + business validation pipeline."""

    invoice: Invoice | None
    status: DocumentStatus
    anomalies: list[str]
    extraction_mode: str  # "text" (pymupdf) or "pdf" (native base64 document)
    extracted_text_length: int
    metrics: LLMCallMetrics


def extract_text_with_pymupdf(pdf_bytes: bytes) -> str:
    """
    Opens raw PDF bytes in RAM using PyMuPDF (fitz) and concatenates text from all pages.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages_text: list[str] = []
    for page_num, page in enumerate(doc, start=1):
        pages_text.append(f"--- PAGE {page_num} ---\n{page.get_text('text')}")
    doc.close()
    return "\n".join(pages_text).strip()


def _extract_json_substring(raw_text: str) -> str:
    """
    Finds the outermost {...} JSON object in raw_text (strips markdown ```json fences if present).
    """
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def extract_invoice_from_pdf(
    pdf_bytes: bytes,
    mode: str = "text",
    verify_tools: bool = False,
) -> ExtractionResult:
    """
    Full pipeline:
      1. Reads PDF (either via PyMuPDF text extraction or native Base64 PDF block)
      2. Calls LLM with Pydantic structured output (`Invoice`)
      3. Runs deterministic business validation (`validate_invoice_business_rules`)
      4. Computes status ('valid' vs 'needs_review') and token cost metrics
    """
    extracted_text = extract_text_with_pymupdf(pdf_bytes)
    text_len = len(extracted_text)

    # Check if we are talking to local Ollama or Anthropic Cloud
    is_local_ollama = (
        "11434" in settings.anthropic_base_url or settings.anthropic_api_key == "ollama"
    )

    # If the PDF is a scan (almost 0 characters of text in PyMuPDF) and mode == "text",
    # warn in anomalies or auto-switch if on cloud
    scan_warning: list[str] = []
    if text_len < 20 and mode == "text":
        scan_warning.append(
            "PyMuPDF extracted < 20 characters (likely a scanned image PDF). Use mode='pdf' with a multimodal model."
        )

    schema_json_str = json.dumps(Invoice.model_json_schema(), indent=2)

    # Build the user message content based on mode ("text" vs "pdf")
    if mode == "pdf" and not is_local_ollama:
        pdf_b64 = base64.standard_b64encode(pdf_bytes).decode("ascii")
        user_content: str | list[dict] = [
            {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": pdf_b64,
                },
            },
            {
                "type": "text",
                "text": "Extract all invoice fields from this PDF into the Invoice schema.",
            },
        ]
    else:
        # For PyMuPDF text mode (or local Ollama which doesn't accept type="document" PDF blocks):
        if mode == "pdf" and is_local_ollama:
            scan_warning.append(
                "Note: Local Ollama does not support Anthropic native Base64 PDF blocks; fell back to PyMuPDF text."
            )
        user_content = (
            f"Extract the invoice data from the following PDF text.\n"
            f"Return ONLY a single valid JSON object matching this exact JSON Schema:\n"
            f"{schema_json_str}\n\n"
            f"PDF TEXT:\n{extracted_text}\n/no_think"
        )

    start_time = time.perf_counter()

    # Call the LLM:
    # - On Anthropic Cloud: use `client.messages.parse(..., output_format=Invoice)`
    # - On Local Ollama: use `client.messages.create(...)` + `Invoice.model_validate_json(...)`
    parse_error: str | None = None
    if not is_local_ollama:
        response = client.messages.parse(
            model=settings.model,
            max_tokens=settings.llm_max_tokens,
            system=EXTRACTION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
            output_format=Invoice,
        )
        invoice: Invoice | None = response.parsed_output
    else:
        response = client.messages.create(
            model=settings.model,
            max_tokens=settings.llm_max_tokens,
            system=EXTRACTION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
        text_parts = [block.text for block in response.content if block.type == "text"]
        raw_output = "\n".join(text_parts).strip()
        json_str = _extract_json_substring(raw_output)
        try:
            invoice = Invoice.model_validate_json(json_str)
        except ValidationError as exc:
            invoice = None
            parse_error = f"Pydantic ValidationError: {exc.errors()[0]['msg']}"

    latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    cost_usd, haiku_equiv_usd = compute_cost_usd(
        settings.model, input_tokens, output_tokens
    )

    metrics = LLMCallMetrics(
        model=settings.model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        haiku_equiv_cost_usd=haiku_equiv_usd,
        stop_reason=response.stop_reason,
    )

    logger.info(
        "Invoice extraction | mode=%s model=%s stop_reason=%s in_tokens=%d out_tokens=%d latency_ms=%.1f haiku_equiv=$%.6f",
        mode,
        metrics.model,
        metrics.stop_reason,
        metrics.input_tokens,
        metrics.output_tokens,
        metrics.latency_ms,
        metrics.haiku_equiv_cost_usd,
    )

    # Check truncation first!
    anomalies = list(scan_warning)
    if response.stop_reason == "max_tokens":
        anomalies.append("LLM output was truncated (stop_reason == 'max_tokens')")
    if parse_error:
        anomalies.append(parse_error)

    if invoice is None:
        anomalies.append("Failed to parse structured Invoice output")
        return ExtractionResult(
            invoice=None,
            status=DocumentStatus.FAILED,
            anomalies=anomalies,
            extraction_mode=mode,
            extracted_text_length=text_len,
            metrics=metrics,
        )

    if verify_tools:
        tool_anomalies, tool_metrics = verify_invoice_with_tools(invoice)
        anomalies.extend(tool_anomalies)
        metrics.input_tokens += tool_metrics.input_tokens
        metrics.output_tokens += tool_metrics.output_tokens
        metrics.latency_ms += tool_metrics.latency_ms
        metrics.cost_usd += tool_metrics.cost_usd
        metrics.haiku_equiv_cost_usd += tool_metrics.haiku_equiv_cost_usd

    # Run deterministic accounting business rules
    anomalies.extend(validate_invoice_business_rules(invoice))
    status = (
        DocumentStatus.VALID if len(anomalies) == 0 else DocumentStatus.NEEDS_REVIEW
    )

    return ExtractionResult(
        invoice=invoice,
        status=status,
        anomalies=anomalies,
        extraction_mode=mode,
        extracted_text_length=text_len,
        metrics=metrics,
    )
