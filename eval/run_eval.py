import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure `import app.*` works when running `uv run python eval/run_eval.py` from repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import settings
from app.extraction import extract_invoice_from_pdf


def _norm_str(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip()


def _money_eq(a: Any, b: Any, tol: float = 0.01) -> bool:
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol


def compare_with_ground_truth(
    pred_dict: dict[str, Any] | None, truth: dict[str, Any]
) -> dict[str, bool]:
    """Compares a single extracted Invoice dict field-by-field against ground-truth JSON."""
    fields = [
        "invoice_number",
        "invoice_date",
        "due_date",
        "vendor_siren",
        "vendor_vat_number",
        "total_ht",
        "total_vat",
        "total_ttc",
        "lines_exact",
    ]
    if pred_dict is None:
        return {f: False for f in fields}

    pred_lines = pred_dict.get("lines") or []
    truth_lines = truth.get("lines") or []
    lines_match = len(pred_lines) == len(truth_lines) and all(
        _money_eq(pl.get("total_ht"), tl.get("total_ht"))
        and _money_eq(pl.get("unit_price_ht"), tl.get("unit_price_ht"))
        and _money_eq(pl.get("vat_rate"), tl.get("vat_rate"), tol=0.05)
        for pl, tl in zip(pred_lines, truth_lines)
    )

    return {
        "invoice_number": _norm_str(pred_dict.get("invoice_number"))
        == _norm_str(truth.get("invoice_number")),
        "invoice_date": _norm_str(pred_dict.get("invoice_date"))
        == _norm_str(truth.get("invoice_date")),
        "due_date": _norm_str(pred_dict.get("due_date"))
        == _norm_str(truth.get("due_date")),
        "vendor_siren": _norm_str(pred_dict.get("vendor_siren")).replace(" ", "")
        == _norm_str(truth.get("vendor_siren")).replace(" ", ""),
        "vendor_vat_number": _norm_str(pred_dict.get("vendor_vat_number")).replace(
            " ", ""
        )
        == _norm_str(truth.get("vendor_vat_number")).replace(" ", ""),
        "total_ht": _money_eq(pred_dict.get("total_ht"), truth.get("total_ht")),
        "total_vat": _money_eq(pred_dict.get("total_vat"), truth.get("total_vat")),
        "total_ttc": _money_eq(pred_dict.get("total_ttc"), truth.get("total_ttc")),
        "lines_exact": lines_match,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate invoice extraction accuracy, latency & cost."
    )
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "eval" / "data")
    parser.add_argument(
        "--limit", type=int, default=0, help="Limit number of docs (0 = all)"
    )
    parser.add_argument("--mode", choices=["text", "pdf"], default="text")
    parser.add_argument(
        "--verify-tools",
        action="store_true",
        help="Also run external API tool verification",
    )
    parser.add_argument(
        "--tag", type=str, default="", help="Optional label for output JSON file"
    )
    args = parser.parse_args()

    pdf_files = sorted(args.data_dir.glob("invoice_*.pdf"))
    if args.limit > 0:
        pdf_files = pdf_files[: args.limit]
    if not pdf_files:
        raise SystemExit(f"No invoice_*.pdf files found in {args.data_dir}")

    print(
        f"Running eval on {len(pdf_files)} invoices | model={settings.model} "
        f"| mode={args.mode} | verify_tools={args.verify_tools}\n"
    )

    per_doc_results: list[dict[str, Any]] = []
    field_names: list[str] = []

    for idx, pdf_path in enumerate(pdf_files, start=1):
        truth_path = pdf_path.with_suffix(".json")
        truth = json.loads(truth_path.read_text(encoding="utf-8"))

        result = extract_invoice_from_pdf(
            pdf_bytes=pdf_path.read_bytes(),
            mode=args.mode,
            verify_tools=args.verify_tools,
        )
        pred_dict = result.invoice.model_dump() if result.invoice is not None else None
        scores = compare_with_ground_truth(pred_dict, truth)
        if not field_names:
            field_names = list(scores.keys())

        doc_exact = all(scores.values())
        status_str = str(result.status)
        status_ok = status_str == truth.get("expected_status")

        mark = "✅" if (doc_exact and status_ok) else "⚠️"
        print(
            f"[{idx:02d}/{len(pdf_files):02d}] {pdf_path.name} {mark} | "
            f"exact={doc_exact} | status={status_str} (expected {truth.get('expected_status')}) | "
            f"{result.metrics.latency_ms:.0f} ms | in={result.metrics.input_tokens} out={result.metrics.output_tokens}"
        )

        per_doc_results.append(
            {
                "file": pdf_path.name,
                "doc_exact_match": doc_exact,
                "predicted_status": status_str,
                "expected_status": truth.get("expected_status"),
                "status_match": status_ok,
                "field_scores": scores,
                "anomalies": result.anomalies,
                "latency_ms": result.metrics.latency_ms,
                "input_tokens": result.metrics.input_tokens,
                "output_tokens": result.metrics.output_tokens,
                "cost_usd": result.metrics.cost_usd,
                "haiku_equiv_cost_usd": result.metrics.haiku_equiv_cost_usd,
            }
        )

    n = len(per_doc_results)
    field_acc = {
        f: round(100.0 * sum(1 for r in per_doc_results if r["field_scores"][f]) / n, 1)
        for f in field_names
    }
    exact_match_pct = round(
        100.0 * sum(1 for r in per_doc_results if r["doc_exact_match"]) / n, 1
    )
    status_acc_pct = round(
        100.0 * sum(1 for r in per_doc_results if r["status_match"]) / n, 1
    )
    mean_latency_ms = round(sum(r["latency_ms"] for r in per_doc_results) / n, 1)
    mean_cost_usd = sum(r["cost_usd"] for r in per_doc_results) / n
    mean_haiku_equiv = sum(r["haiku_equiv_cost_usd"] for r in per_doc_results) / n

    print("\n" + "=" * 72)
    print(
        f"EVAL SUMMARY — {settings.model} (n={n}, mode={args.mode}, tools={args.verify_tools})"
    )
    print("=" * 72)
    for f, pct in field_acc.items():
        print(f"  • {f:<20}: {pct:5.1f}%")
    print("-" * 72)
    print(f"  ★ Document 100% Exact Match : {exact_match_pct:5.1f}%")
    print(f"  ★ Status Accuracy (valid/review): {status_acc_pct:5.1f}%")
    print(f"  ⏱ Mean Latency / doc        : {mean_latency_ms:.0f} ms")
    print(
        f"  💰 Mean Cost / doc          : ${mean_cost_usd:.6f} (Haiku-equiv: ${mean_haiku_equiv:.6f})"
    )
    print("=" * 72)

    print("\nMarkdown row for README.md:")
    print(
        "| Model | Mode | Doc Exact Match | TTC Acc | SIREN Acc | Status Acc | Mean Latency | Mean Cost / Doc |"
    )
    print("|---|---|---|---|---|---|---|---|")
    displayed_cost = (
        f"${mean_cost_usd:.5f}"
        if mean_cost_usd > 0
        else f"$0 (local, ~${mean_haiku_equiv:.5f} Haiku eq.)"
    )
    print(
        f"| `{settings.model}` | `{args.mode}` | **{exact_match_pct}%** | "
        f"{field_acc['total_ttc']}% | {field_acc['vendor_siren']}% | {status_acc_pct}% | "
        f"{mean_latency_ms:.0f} ms | {displayed_cost} |"
    )

    safe_model = settings.model.replace(":", "_").replace("/", "_")
    tag_suffix = f"_{args.tag}" if args.tag else ""
    out_path = REPO_ROOT / "eval" / f"results_{safe_model}_{args.mode}{tag_suffix}.json"
    out_path.write_text(
        json.dumps(
            {
                "model": settings.model,
                "mode": args.mode,
                "verify_tools": args.verify_tools,
                "count": n,
                "exact_match_pct": exact_match_pct,
                "status_accuracy_pct": status_acc_pct,
                "field_accuracy_pct": field_acc,
                "mean_latency_ms": mean_latency_ms,
                "mean_cost_usd": mean_cost_usd,
                "mean_haiku_equiv_cost_usd": mean_haiku_equiv,
                "documents": per_doc_results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved detailed report to {out_path}")


if __name__ == "__main__":
    main()
