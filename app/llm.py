import logging
import time
from dataclasses import dataclass
import json
from collections.abc import Iterator

import anthropic

from app.config import settings

# Standard Python logger (prints to container stdout -> visible in `docker compose logs api`)
logger = logging.getLogger("invoice_extractor.llm")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Price table in USD per 1,000,000 (1M) tokens: (input_price_per_1m, output_price_per_1m)
# Reference: Haiku 4.5/5.5 pricing vs Sonnet pricing vs local Ollama
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "qwen3:8b": (0.0, 0.0),  # Local Ollama is free, but we also compute Haiku-equivalent below!
}

# Fallback pricing used to estimate cloud cost when running a local model like qwen3:8b
HAIKU_REFERENCE_PRICING_PER_1M: tuple[float, float] = (0.10, 0.50)


@dataclass
class LLMCallMetrics:
    """Plain data container (like a Dart class with final fields) holding one call's stats."""
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    haiku_equiv_cost_usd: float
    stop_reason: str | None


def compute_cost_usd(model: str, input_tokens: int, output_tokens: int) -> tuple[float, float]:
    """
    Returns (actual_cost_usd, haiku_equivalent_cost_usd).
    Formula: (input_tokens / 1_000_000) * input_price + (output_tokens / 1_000_000) * output_price
    """
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, HAIKU_REFERENCE_PRICING_PER_1M)
    actual_cost = (input_tokens * in_price + output_tokens * out_price) / 1_000_000

    ref_in, ref_out = HAIKU_REFERENCE_PRICING_PER_1M
    haiku_equiv = (input_tokens * ref_in + output_tokens * ref_out) / 1_000_000
    return round(actual_cost, 8), round(haiku_equiv, 8)


# Create ONE shared Anthropic client for the whole process (reuses underlying HTTP connection pool)
client = anthropic.Anthropic(
    api_key=settings.anthropic_api_key,
    base_url=settings.anthropic_base_url,
    timeout=settings.llm_timeout_seconds,
    max_retries=settings.llm_max_retries,
)


def ask_llm(
    question: str,
    system_prompt: str = "You are a concise financial document assistant. Answer clearly.",
    max_tokens: int | None = None,
) -> tuple[str, LLMCallMetrics]:
    """
    Sends a synchronous prompt to the LLM, logs token usage + latency + cost,
    checks stop_reason, and returns (answer_text, metrics).
    """
    effective_max_tokens = max_tokens or settings.llm_max_tokens
    start_time = time.perf_counter()

    # 1. Call the Messages API
    response = client.messages.create(
        model=settings.model,
        max_tokens=effective_max_tokens,
        system=system_prompt,
        messages=[
            {"role": "user", "content": question},
        ],
    )

    # 2. Measure wall-clock latency in milliseconds
    latency_ms = round((time.perf_counter() - start_time) * 1000, 1)

    # 3. Extract token counts from response.usage
    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    cost_usd, haiku_equiv_usd = compute_cost_usd(settings.model, input_tokens, output_tokens)

    metrics = LLMCallMetrics(
        model=settings.model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        haiku_equiv_cost_usd=haiku_equiv_usd,
        stop_reason=response.stop_reason,
    )

    # 4. Log every call clearly to stdout
    logger.info(
        "LLM call | model=%s stop_reason=%s in_tokens=%d out_tokens=%d latency_ms=%.1f cost_usd=$%.6f (haiku_equiv=$%.6f)",
        metrics.model,
        metrics.stop_reason,
        metrics.input_tokens,
        metrics.output_tokens,
        metrics.latency_ms,
        metrics.cost_usd,
        metrics.haiku_equiv_cost_usd,
    )

    # 5. Extract text blocks (note: reasoning models like qwen3 or Claude with thinking
    #    may return a ThinkingBlock first, then a TextBlock — so we filter for type == "text"!)
    text_parts = [block.text for block in response.content if block.type == "text"]
    answer_text = "\n".join(text_parts).strip()

    return answer_text, metrics

def stream_ask_llm(
    question: str,
    system_prompt: str = "You are a concise financial document assistant. Answer clearly.",
    max_tokens: int | None = None,
) -> Iterator[str]:
    """
    Generator (like `Stream<String>` with `yield` in Dart) that yields Server-Sent Events (SSE)
    as tokens arrive from the LLM, then logs final token usage & cost at the end of the stream.
    """
    effective_max_tokens = max_tokens or settings.llm_max_tokens
    start_time = time.perf_counter()

    try:
        # `client.messages.stream(...)` opens a streaming HTTP connection to the LLM
        with client.messages.stream(
            model=settings.model,
            max_tokens=effective_max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": question}],
        ) as stream:
            # `stream.text_stream` yields each text token chunk as soon as it arrives
            for text_delta in stream.text_stream:
                payload = json.dumps({"type": "text_delta", "delta": text_delta}, ensure_ascii=False)
                yield f"data: {payload}\n\n"

            # Once the stream finishes, fetch the complete final Message object for usage & stop_reason
            final_message = stream.get_final_message()

        latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
        input_tokens = final_message.usage.input_tokens
        output_tokens = final_message.usage.output_tokens
        cost_usd, haiku_equiv_usd = compute_cost_usd(settings.model, input_tokens, output_tokens)

        logger.info(
            "LLM stream | model=%s stop_reason=%s in_tokens=%d out_tokens=%d latency_ms=%.1f cost_usd=$%.6f (haiku_equiv=$%.6f)",
            settings.model,
            final_message.stop_reason,
            input_tokens,
            output_tokens,
            latency_ms,
            cost_usd,
            haiku_equiv_usd,
        )

        # Send a final "done" SSE event with token counts, stop_reason, and cost
        done_payload = json.dumps(
            {
                "type": "message_done",
                "stop_reason": final_message.stop_reason,
                "truncated": final_message.stop_reason == "max_tokens",
                "usage": {
                    "model": settings.model,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "latency_ms": latency_ms,
                    "cost_usd": cost_usd,
                    "haiku_equiv_cost_usd": haiku_equiv_usd,
                },
            },
            ensure_ascii=False,
        )
        yield f"data: {done_payload}\n\n"

    except anthropic.APIError as exc:
        # If an error happens mid-stream, HTTP headers (200 OK) were already sent,
        # so we emit an SSE error event before closing the stream.
        error_payload = json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=False)
        yield f"data: {error_payload}\n\n"