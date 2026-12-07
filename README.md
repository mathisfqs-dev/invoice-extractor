# Invoice Extractor

Automated extraction and compliance triage for French B2B supplier invoices ahead of the 2026–2027 mandatory e-invoicing reform.
Turns raw invoice PDFs into validated structured JSON, enforces deterministic accounting rules (`HT + TVA == TTC`, legal French VAT rates), verifies suppliers live against official French/EU registries, and flags anomalies as `needs_review` with per-call cost and latency tracking.

## Architecture

```mermaid
flowchart LR
    PDF["Invoice PDF"] --> Extract["PyMuPDF Text / Base64 PDF"]
    Extract --> LLM["LLM Structured Output (Pydantic Invoice)"]
    LLM --> Rules["Accounting Rules (Math & French VAT)"]
    LLM --> Tools["Agentic Tool Audit (INSEE SIREN, EU VIES, ECB)"]
    Rules & Tools --> DB[("PostgreSQL 17 + pgvector (JSONB + Cost/Latency)")]
```

## Quickstart

*(Requires Docker + either local [Ollama](https://ollama.com) with `qwen3:8b`, or an Anthropic API key in `.env`.)*

```sh
git clone https://github.com/mathisfqs-dev/invoice-extractor.git && cd invoice-extractor
cp .env.example .env
docker compose up --build -d
```

## Demo (`curl`)

```sh
# 1. Clean invoice -> status: "valid" (live SIREN + EU VIES verification)
curl -s -X POST "http://localhost:8000/documents?mode=text&verify_tools=true" \
  -F "file=@eval/data/invoice_001.pdf" | python3 -m json.tool

# 2. Accounting trap (+100 EUR TTC mismatch) -> status: "needs_review"
curl -s -X POST "http://localhost:8000/documents?mode=text&verify_tools=false" \
  -F "file=@eval/data/invoice_017.pdf" | python3 -m json.tool

# 3. Filter quarantined invoices
curl -s "http://localhost:8000/documents?status=needs_review" | python3 -m json.tool

# 4. SSE token streaming
curl -N -X POST http://localhost:8000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize French standard VAT rates in one line /no_think"}'
```

## Evaluation (`eval/`)

`eval/generate.py` builds 20 synthetic French invoices with exact ground-truth JSON (`001–016` clean, `017–020` deliberate math/VAT/SIREN traps). Run the benchmark with:

```sh
ANTHROPIC_BASE_URL=http://localhost:11434 uv run --env-file .env python eval/run_eval.py
```

| Model | Mode | Doc Exact Match | TTC Acc | SIREN Acc | Status Acc | Mean Latency | Mean Cost / Doc |
|---|---|---|---|---|---|---|---|
| `qwen3:8b` *(local smoke, n=3)* | `text` | **100.0%** | 100.0% | 100.0% | 100.0% | ~90.2 s | $0 *(~$0.00052 Haiku eq.)* |

## Known Limits & Next Steps

- **Scanned image PDFs:** `mode=text` (`PyMuPDF`) extracts `< 20` chars on JPEG scans; auto-fallback to `mode=pdf` (multimodal Claude) handles scans.
- **Registry rate limits & outages:** EU VIES member-state servers occasionally return `MS_UNAVAILABLE` (degraded gracefully via `is_error: True`); next step is caching verified `(siren, vat_number)` in Postgres with a monthly refresh job.
- **High-volume routing:** Route 100% of volume through a fast model + deterministic Python workflow first, escalating only `needs_review` documents to a frontier model or human reviewer.
