import json
import random
from pathlib import Path

import fitz  # PyMuPDF

# Real French companies with valid 9-digit SIREN numbers (for Day 5 Government API tool-calling!)
VENDORS = [
    ("EDF SA", "552081317", "FR03552081317", "22-30 Avenue de Wagram, 75008 Paris"),
    ("ORANGE SA", "380129866", "FR89380129866", "111 Quai du Président Roosevelt, 92130 Issy-les-Moulineaux"),
    ("OVH SAS", "424761419", "FR22424761419", "2 Rue Kellermann, 59100 Roubaix"),
    ("SNCF VOYAGEURS", "519037584", "FR12519037584", "4 Rue André Campra, 93210 Saint-Denis"),
    ("DOCTOLIB SAS", "794598813", "FR45794598813", "54 Quai Charles Pasqua, 92300 Levallois-Perret"),
    ("FREE PRO SAS", "499247138", "FR60499247138", "8 Rue de la Ville-l'Évêque, 75008 Paris"),
]

CUSTOMERS = [
    "ACME LOGISTIQUE SAS",
    "BOULANGERIE DU PARC SARL",
    "CABINET DUPONT CONSEIL",
    "ATELIER LUMIÈRE SAS",
]

CATALOG = [
    ("Abonnement Fibre Pro 1 Gbps", 120.00, 20.0),
    ("Serveur Dédié Bare Metal 64 Go RAM", 250.00, 20.0),
    ("Prestation d'intégration API IA (Jour/Homme)", 850.00, 20.0),
    ("Forfait Électricité Base Professionnel (kWh)", 1.45, 20.0),
    ("Billet TGV Pro Paris - Lyon (Aller-Retour)", 140.00, 10.0),
    ("Maintenance logicielle mensuelle", 300.00, 20.0),
    ("Formation équipe technique (demi-journée)", 450.00, 20.0),
    ("Fourniture matériel réseau Switch 24 ports", 180.00, 20.0),
]


def draw_invoice_pdf(data: dict, pdf_path: Path, layout_variant: int = 0) -> None:
    """
    Renders a clean, realistic B2B French invoice PDF from a ground-truth dict using PyMuPDF.
    Varies header phrasing across 3 layout templates to test LLM extraction robustness.
    """
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # Standard A4 size in points

    # Title & Vendor Header
    title_label = ["FACTURE", "FACTURE FOURNISSEUR", "NOTE D'HONORAIRES / FACTURE"][layout_variant % 3]
    page.insert_text((45, 50), title_label, fontsize=18, fontname="helv")
    page.insert_text((45, 75), f"Référence : {data['invoice_number']}", fontsize=11, fontname="helv")
    page.insert_text((45, 92), f"Date d'émission : {data['invoice_date']}", fontsize=10, fontname="helv")
    if data.get("due_date"):
        page.insert_text((45, 108), f"Date d'échéance : {data['due_date']}", fontsize=10, fontname="helv")

    # Vendor block
    page.insert_text((45, 145), "ÉMETTEUR (FOURNISSEUR) :", fontsize=10, fontname="helv")
    page.insert_text((45, 162), data["vendor_name"], fontsize=12, fontname="helv")
    page.insert_text((45, 178), f"SIREN : {data['vendor_siren']}", fontsize=10, fontname="helv")
    page.insert_text((45, 194), f"N° TVA Intracom. : {data['vendor_vat_number']}", fontsize=10, fontname="helv")

    # Customer block
    page.insert_text((330, 145), "FACTURÉ À (CLIENT) :", fontsize=10, fontname="helv")
    page.insert_text((330, 162), data["customer_name"], fontsize=12, fontname="helv")
    page.insert_text((330, 178), f"Devise : {data['currency']}", fontsize=10, fontname="helv")

    # Table Header
    y = 250
    page.draw_line((45, y - 14), (550, y - 14))
    page.insert_text((45, y), "Désignation", fontsize=10, fontname="helv")
    page.insert_text((310, y), "Qté", fontsize=10, fontname="helv")
    page.insert_text((365, y), "PU HT", fontsize=10, fontname="helv")
    page.insert_text((435, y), "TVA %", fontsize=10, fontname="helv")
    page.insert_text((490, y), "Total HT", fontsize=10, fontname="helv")
    page.draw_line((45, y + 8), (550, y + 8))

    # Table Rows
    y += 28
    for line in data["lines"]:
        page.insert_text((45, y), line["description"][:42], fontsize=9.5, fontname="helv")
        page.insert_text((310, y), f"{line['quantity']}", fontsize=9.5, fontname="helv")
        page.insert_text((365, y), f"{line['unit_price_ht']:.2f}", fontsize=9.5, fontname="helv")
        page.insert_text((435, y), f"{line['vat_rate']}%", fontsize=9.5, fontname="helv")
        page.insert_text((490, y), f"{line['total_ht']:.2f}", fontsize=9.5, fontname="helv")
        y += 22

    page.draw_line((45, y), (550, y))

    # Totals block
    y += 30
    page.insert_text((370, y), f"Total HT : {data['total_ht']:.2f} {data['currency']}", fontsize=11, fontname="helv")
    y += 20
    page.insert_text((370, y), f"Total TVA : {data['total_vat']:.2f} {data['currency']}", fontsize=11, fontname="helv")
    y += 22
    page.insert_text((370, y), f"Net à payer TTC : {data['total_ttc']:.2f} {data['currency']}", fontsize=12, fontname="helv")

    doc.save(str(pdf_path))
    doc.close()


def generate_dataset(output_dir: Path, count: int = 20) -> None:
    """
    Generates `count` invoice PDFs + matching ground-truth JSON files in `output_dir`.
    - Invoices 1..16 are accounting-valid ("valid").
    - Invoices 17..20 contain intentional anomalies ("needs_review") to test business validation!
    """
    random.seed(42)  # Deterministic dataset so eval runs are 100% reproducible
    output_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(1, count + 1):
        vendor_name, siren, vat_num, _addr = VENDORS[(idx - 1) % len(VENDORS)]
        customer_name = CUSTOMERS[(idx - 1) % len(CUSTOMERS)]
        inv_num = f"FAC-2026-{idx:04d}"
        day = ((idx * 3) % 28) + 1
        inv_date = f"2026-11-{day:02d}"
        due_date = f"2026-12-{day:02d}"

        # Pick 2 or 3 line items
        num_lines = 2 if idx % 2 == 0 else 3
        chosen_items = random.sample(CATALOG, k=num_lines)
        lines = []
        for desc, unit_price, vat_rate in chosen_items:
            qty = float(random.choice([1, 2, 3, 5, 10]))
            line_ht = round(qty * unit_price, 2)
            lines.append(
                {
                    "description": desc,
                    "quantity": qty,
                    "unit_price_ht": unit_price,
                    "vat_rate": vat_rate,
                    "total_ht": line_ht,
                }
            )

        total_ht = round(sum(l["total_ht"] for l in lines), 2)
        total_vat = round(sum(l["total_ht"] * (l["vat_rate"] / 100.0) for l in lines), 2)
        total_ttc = round(total_ht + total_vat, 2)
        expected_status = "valid"

        # Inject deliberate accounting traps into invoices 17..20!
        if idx == 17:
            # Trap 1: TTC doesn't match HT + TVA (+100 EUR error)
            total_ttc = round(total_ttc + 100.0, 2)
            expected_status = "needs_review"
        elif idx == 18:
            # Trap 2: Sum of lines doesn't match invoice Total HT
            total_ht = round(total_ht + 50.0, 2)
            expected_status = "needs_review"
        elif idx == 19:
            # Trap 3: Obsolete/illegal French VAT rate (19.6%)
            lines[0]["vat_rate"] = 19.6
            expected_status = "needs_review"
        elif idx == 20:
            # Trap 4: Fake/corrupted SIREN (only 8 digits instead of 9)
            siren = "12345678"
            expected_status = "needs_review"

        ground_truth = {
            "invoice_number": inv_num,
            "invoice_date": inv_date,
            "due_date": due_date,
            "vendor_name": vendor_name,
            "vendor_siren": siren,
            "vendor_vat_number": vat_num,
            "customer_name": customer_name,
            "currency": "EUR",
            "lines": lines,
            "total_ht": total_ht,
            "total_vat": total_vat,
            "total_ttc": total_ttc,
            "expected_status": expected_status,
        }

        stem = f"invoice_{idx:03d}"
        pdf_path = output_dir / f"{stem}.pdf"
        json_path = output_dir / f"{stem}.json"

        draw_invoice_pdf(ground_truth, pdf_path, layout_variant=idx)
        json_path.write_text(json.dumps(ground_truth, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Generated {count} PDFs + ground-truth JSONs in {output_dir}")


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent / "data"
    generate_dataset(data_dir, count=20)