import re
from pydantic import BaseModel, Field

# Official French VAT rates in percent (20% standard, 10% intermediate, 5.5% reduced, 2.1% super-reduced, 0% exempt)
VALID_FRENCH_VAT_RATES: set[float] = {0.0, 2.1, 5.5, 10.0, 20.0}


class InvoiceLine(BaseModel):
    """A single line item on an invoice."""
    description: str = Field(..., description="Description of the product or service sold")
    quantity: float = Field(..., description="Quantity of units billed (e.g. 1, 2.5, 10)")
    unit_price_ht: float = Field(..., description="Unit price excluding VAT (HT) in account currency")
    vat_rate: float = Field(
        default=20.0,
        description="VAT rate in percent for this line (e.g. 20.0 for 20%, 10.0 for 10%, 5.5 for 5.5%)",
    )
    total_ht: float = Field(..., description="Line total excluding VAT (quantity * unit_price_ht)")


class Invoice(BaseModel):
    """Structured data extracted from a French B2B supplier invoice."""
    invoice_number: str = Field(..., description="Unique invoice reference or number (e.g. FAC-2026-0042)")
    invoice_date: str = Field(..., description="Invoice issue date formatted as YYYY-MM-DD")
    due_date: str | None = Field(default=None, description="Payment due date formatted as YYYY-MM-DD, or null")
    vendor_name: str = Field(..., description="Legal name (raison sociale) of the supplier issuing the invoice")
    vendor_siren: str | None = Field(
        default=None,
        description="9-digit French SIREN number of the vendor without spaces (e.g. '552081317'), or null if absent",
    )
    vendor_vat_number: str | None = Field(
        default=None,
        description="Intra-community VAT number (e.g. 'FR12552081317') without spaces, or null if absent",
    )
    customer_name: str | None = Field(default=None, description="Name of the billed client company")
    currency: str = Field(default="EUR", description="3-letter ISO currency code (e.g. EUR, USD, GBP)")
    lines: list[InvoiceLine] = Field(
        default_factory=list,
        description="All individual line items listed on the invoice table",
    )
    total_ht: float = Field(..., description="Total amount excluding tax (Total HT)")
    total_vat: float = Field(..., description="Total Value Added Tax amount (Total TVA)")
    total_ttc: float = Field(..., description="Total amount including tax to pay (Total TTC)")


def validate_invoice_business_rules(invoice: Invoice) -> list[str]:
    """
    Runs deterministic accounting & French regulatory checks on a schema-valid Invoice.
    Returns a list of human-readable anomaly strings.
    - If the list is empty ([]): the invoice gets status = 'valid'.
    - If the list is non-empty: the invoice gets status = 'needs_review'.
    """
    anomalies: list[str] = []

    # Rule 1: Each line's quantity * unit_price_ht must equal line.total_ht (±0.02 tolerance for cent rounding)
    for idx, line in enumerate(invoice.lines, start=1):
        expected_line_ht = round(line.quantity * line.unit_price_ht, 2)
        if abs(expected_line_ht - line.total_ht) > 0.02:
            anomalies.append(
                f"Line {idx} ({line.description}): quantity ({line.quantity}) * unit_price_ht ({line.unit_price_ht:.2f}) "
                f"= {expected_line_ht:.2f} != line total_ht ({line.total_ht:.2f})"
            )

        # Rule 2: French VAT rate must be one of {20.0, 10.0, 5.5, 2.1, 0.0}
        if round(line.vat_rate, 1) not in VALID_FRENCH_VAT_RATES:
            anomalies.append(
                f"Line {idx}: invalid French VAT rate {line.vat_rate}% (allowed: 20%, 10%, 5.5%, 2.1%, 0%)"
            )

    # Rule 3: Sum of line totals must equal invoice.total_ht (±0.05 tolerance)
    if invoice.lines:
        sum_lines_ht = round(sum(line.total_ht for line in invoice.lines), 2)
        if abs(sum_lines_ht - invoice.total_ht) > 0.05:
            anomalies.append(
                f"Sum of lines HT ({sum_lines_ht:.2f}) != invoice total_ht ({invoice.total_ht:.2f})"
            )
    else:
        anomalies.append("Invoice contains zero line items")

    # Rule 4: Total HT + Total VAT must equal Total TTC (±0.05 tolerance)
    expected_ttc = round(invoice.total_ht + invoice.total_vat, 2)
    if abs(expected_ttc - invoice.total_ttc) > 0.05:
        anomalies.append(
            f"total_ht ({invoice.total_ht:.2f}) + total_vat ({invoice.total_vat:.2f}) "
            f"= {expected_ttc:.2f} != total_ttc ({invoice.total_ttc:.2f})"
        )

    # Rule 5: Amounts must be strictly positive
    if invoice.total_ttc <= 0 or invoice.total_ht < 0 or invoice.total_vat < 0:
        anomalies.append(
            f"Non-positive totals detected (HT={invoice.total_ht}, TVA={invoice.total_vat}, TTC={invoice.total_ttc})"
        )

    # Rule 6: SIREN format check (if present, must be exactly 9 digits after removing spaces)
    if invoice.vendor_siren is not None:
        clean_siren = invoice.vendor_siren.replace(" ", "").strip()
        if not re.fullmatch(r"\d{9}", clean_siren):
            anomalies.append(f"Invalid SIREN format '{invoice.vendor_siren}' (must be 9 digits)")

    return anomalies