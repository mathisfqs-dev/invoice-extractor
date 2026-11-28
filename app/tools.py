import json
import logging
import re
import time
from typing import Any

import httpx

from app.config import settings
from app.llm import LLMCallMetrics, client, compute_cost_usd
from app.schemas import Invoice

logger = logging.getLogger("invoice_extractor.tools")

MAX_TOOL_TURNS = 5
HTTP_TIMEOUT_SECONDS = 8.0


# ============================================================================
# 1. REAL PUBLIC API FUNCTIONS (Free, keyless, deterministic HTTP calls)
# ============================================================================


def lookup_company(siren: str) -> dict[str, Any]:
    """
    Queries the official French government company registry (INSEE / Annuaire des Entreprises).
    Checks if a 9-digit SIREN exists, is active ('A'), and returns its official legal name.
    """
    clean_siren = siren.replace(" ", "").strip()
    if not re.fullmatch(r"\d{9}", clean_siren):
        return {
            "found": False,
            "siren": clean_siren,
            "reason": "SIREN must be exactly 9 digits",
        }

    url = "https://recherche-entreprises.api.gouv.fr/search"
    resp = httpx.get(
        url, params={"q": clean_siren, "per_page": 1}, timeout=HTTP_TIMEOUT_SECONDS
    )
    resp.raise_for_status()
    data = resp.json()

    results = data.get("results", [])
    if not results:
        return {
            "found": False,
            "siren": clean_siren,
            "reason": "No company registered with this SIREN",
        }

    company = results[0]
    if company.get("siren") != clean_siren:
        return {
            "found": False,
            "siren": clean_siren,
            "reason": "Exact SIREN match not found",
        }

    return {
        "found": True,
        "siren": company.get("siren"),
        "official_name": company.get("nom_complet"),
        "sigle": company.get("sigle"),
        "status": "active" if company.get("etat_administratif") == "A" else "closed",
        "address": company.get("siege", {}).get("adresse"),
    }


def check_vat_number(country_code: str, vat_number: str) -> dict[str, Any]:
    """
    Queries the European Commission VIES REST API to check an intra-EU VAT number.
    Example: country_code='FR', vat_number='03552081317' (strip leading country code if passed).
    """
    cc = country_code.strip().upper()
    num = vat_number.replace(" ", "").strip().upper()
    num = num.removeprefix(cc)

    url = f"https://ec.europa.eu/taxation_customs/vies/rest-api/ms/{cc}/vat/{num}"
    resp = httpx.get(url, timeout=HTTP_TIMEOUT_SECONDS)
    resp.raise_for_status()
    data = resp.json()

    user_error = data.get("userError", "")
    # Member state tax servers occasionally go offline ('MS_UNAVAILABLE' / 'SERVICE_UNAVAILABLE')
    if user_error in {
        "MS_UNAVAILABLE",
        "SERVICE_UNAVAILABLE",
        "TIMEOUT",
        "MS_MAX_CONCURRENT_REQ",
    }:
        return {
            "checked": False,
            "service_unavailable": True,
            "country_code": cc,
            "vat_number": num,
            "note": f"VIES member-state server temporarily unavailable ({user_error}); do NOT flag as fraud.",
        }

    return {
        "checked": True,
        "valid": bool(data.get("isValid", False)),
        "country_code": cc,
        "vat_number": num,
        "registered_name": data.get("name"),
        "user_error": user_error,
    }


def convert_currency(
    amount: float,
    from_currency: str,
    to_currency: str = "EUR",
    date: str | None = None,
) -> dict[str, Any]:
    """
    Converts an amount using official European Central Bank (ECB) rates via Frankfurter API.
    """
    src = from_currency.strip().upper()
    dst = to_currency.strip().upper()
    if src == dst:
        return {
            "amount": amount,
            "from": src,
            "to": dst,
            "rate": 1.0,
            "converted_amount": amount,
        }

    endpoint_date = (
        date.strip()
        if date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", date.strip())
        else "latest"
    )
    url = f"https://api.frankfurter.dev/v1/{endpoint_date}"
    resp = httpx.get(
        url, params={"base": src, "symbols": dst}, timeout=HTTP_TIMEOUT_SECONDS
    )
    resp.raise_for_status()
    data = resp.json()

    rate = data["rates"][dst]
    return {
        "amount": amount,
        "from": src,
        "to": dst,
        "rate_date": data.get("date", endpoint_date),
        "rate": rate,
        "converted_amount": round(amount * rate, 2),
    }


# ============================================================================
# 2. JSON SCHEMA TOOL DEFINITIONS & DISPATCHER
# ============================================================================

VERIFICATION_TOOLS: list[dict[str, Any]] = [
    {
        "name": "lookup_company",
        "description": (
            "Verify a 9-digit French SIREN number against the official French government registry. "
            "Returns whether the SIREN exists, whether the company is active, and its official legal name."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "siren": {
                    "type": "string",
                    "description": "9-digit French SIREN number without spaces, e.g. '552081317'",
                }
            },
            "required": ["siren"],
        },
    },
    {
        "name": "check_vat_number",
        "description": (
            "Verify an EU intra-community VAT number via the European Commission VIES API. "
            "Split 'FR03552081317' into country_code='FR' and vat_number='03552081317'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "country_code": {
                    "type": "string",
                    "description": "2-letter ISO country prefix, e.g. 'FR'",
                },
                "vat_number": {
                    "type": "string",
                    "description": "VAT number body without the 2-letter country prefix, e.g. '03552081317'",
                },
            },
            "required": ["country_code", "vat_number"],
        },
    },
    {
        "name": "convert_currency",
        "description": (
            "Convert an invoice total from a foreign currency (e.g. USD, GBP, CHF) into EUR "
            "using the European Central Bank rate on the invoice_date."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "amount": {"type": "number", "description": "Amount to convert"},
                "from_currency": {
                    "type": "string",
                    "description": "3-letter source currency code, e.g. 'USD'",
                },
                "to_currency": {
                    "type": "string",
                    "description": "3-letter target currency code, default 'EUR'",
                },
                "date": {"type": "string", "description": "Invoice date as YYYY-MM-DD"},
            },
            "required": ["amount", "from_currency"],
        },
    },
]


def execute_tool(name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    """Routes a tool_use name + input dict from the LLM to the matching Python function."""
    if name == "lookup_company":
        return lookup_company(siren=str(tool_input["siren"]))
    if name == "check_vat_number":
        return check_vat_number(
            country_code=str(tool_input["country_code"]),
            vat_number=str(tool_input["vat_number"]),
        )
    if name == "convert_currency":
        return convert_currency(
            amount=float(tool_input["amount"]),
            from_currency=str(tool_input["from_currency"]),
            to_currency=str(tool_input.get("to_currency", "EUR")),
            date=tool_input.get("date"),
        )
    raise ValueError(f"Unknown tool requested by LLM: {name}")


# ============================================================================
# 3. MANUAL AGENTIC TOOL-CALLING LOOP (Zero-Magic Implementation)
# ============================================================================

VERIFICATION_SYSTEM_PROMPT = """You are a French B2B invoice compliance auditor.
Use the provided tools to verify the extracted invoice fields:
1. If `vendor_siren` is a 9-digit number, call `lookup_company` to verify the company exists, is active, and matches `vendor_name` (note: abbreviations/acronyms matter — e.g. 'EDF SA' matches 'ELECTRICITE DE FRANCE', 'SNCF VOYAGEURS' matches 'SNCF VOYAGEURS', 'FREE PRO SAS' matches 'FREE PRO').
2. If `vendor_vat_number` is present (e.g. 'FR03552081317'), call `check_vat_number`. Note: synthetic test invoices may have approximate VAT check-keys; if VIES returns valid=false, report a clear anomaly 'VIES VAT check failed for <vat_number>'. If VIES is unavailable (`service_unavailable: true` or tool error), do NOT report an anomaly.
3. Only call `convert_currency` if `currency` is NOT 'EUR'.

When finished, reply with ONLY a JSON object of the form:
{"anomalies": ["..."], "eur_equivalent_ttc": null}
Use an empty list `[]` for `anomalies` if everything checks out! /no_think"""


def _parse_audit_json(raw_text: str) -> list[str]:
    """Extracts the `anomalies` list from the LLM auditor's final JSON message."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(cleaned[start : end + 1])
            if isinstance(data.get("anomalies"), list):
                return [str(item) for item in data["anomalies"] if item]
        except json.JSONDecodeError:
            pass
    return []


def verify_invoice_with_tools(invoice: Invoice) -> tuple[list[str], LLMCallMetrics]:
    """
    Runs the manual multi-turn tool-calling loop (capped at MAX_TOOL_TURNS)
    and returns (tool_anomalies, aggregated_llm_metrics).
    """
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                "Verify this extracted invoice using the available tools and return your JSON audit:\n"
                f"{invoice.model_dump_json(indent=2)}\n/no_think"
            ),
        }
    ]

    total_in_tokens = 0
    total_out_tokens = 0
    last_stop_reason: str | None = None
    final_text = ""
    start_time = time.perf_counter()

    for turn in range(1, MAX_TOOL_TURNS + 1):
        response = client.messages.create(
            model=settings.model,
            max_tokens=1024,
            system=VERIFICATION_SYSTEM_PROMPT,
            tools=VERIFICATION_TOOLS,  # type: ignore[arg-type]
            messages=messages,  # type: ignore[arg-type]
        )

        total_in_tokens += response.usage.input_tokens
        total_out_tokens += response.usage.output_tokens
        last_stop_reason = response.stop_reason

        # Always append the assistant's turn (including any ToolUseBlocks) to the conversation
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            text_parts = [b.text for b in response.content if b.type == "text"]
            final_text = "\n".join(text_parts).strip()
            break

        # Execute ALL requested tools for this turn and pack ALL tool_results into ONE user message
        tool_results: list[dict[str, Any]] = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            logger.info("Tool call [turn %d] | %s(%s)", turn, block.name, block.input)
            try:
                result_dict = execute_tool(block.name, block.input)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result_dict, ensure_ascii=False),
                    }
                )
            except Exception as exc:
                logger.warning(
                    "Tool error [turn %d] | %s failed: %s", turn, block.name, exc
                )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": f"External API error: {exc}",
                        "is_error": True,
                    }
                )

        messages.append({"role": "user", "content": tool_results})
    else:
        logger.warning("Tool loop hit MAX_TOOL_TURNS (%d) ceiling!", MAX_TOOL_TURNS)

    latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
    cost_usd, haiku_equiv_usd = compute_cost_usd(
        settings.model, total_in_tokens, total_out_tokens
    )

    metrics = LLMCallMetrics(
        model=settings.model,
        input_tokens=total_in_tokens,
        output_tokens=total_out_tokens,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        haiku_equiv_cost_usd=haiku_equiv_usd,
        stop_reason=last_stop_reason,
    )

    logger.info(
        "Tool audit finished | in_tokens=%d out_tokens=%d latency_ms=%.1f haiku_equiv=$%.6f",
        total_in_tokens,
        total_out_tokens,
        latency_ms,
        haiku_equiv_usd,
    )

    return _parse_audit_json(final_text), metrics
