"""Deterministic generator for 40 synthetic Spanish SME business documents (invoices, credit notes, service orders)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .validators import make_valid_cif, make_valid_es_iban, make_valid_nif

_MONTHS_ES = {
    1: "enero", 2: "febrero", 3: "marzo", 4: "abril", 5: "mayo", 6: "junio",
    7: "julio", 8: "agosto", 9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre",
}


def _fmt_es_eur(val: float) -> str:
    sign = "-" if val < 0 else ""
    whole, frac = f"{abs(val):,.2f}".split(".")
    whole = whole.replace(",", ".")
    return f"{sign}{whole},{frac} €"


def _fmt_date_es(iso_str: str, style: int) -> str:
    y, m, d = [int(p) for p in iso_str.split("-")]
    if style == 0:
        return f"{d:02d}/{m:02d}/{y}"
    if style == 1:
        return f"{d} de {_MONTHS_ES[m]} de {y}"
    return iso_str


def _render_doc(spec: dict[str, Any], idx: int) -> str:
    gt = spec["ground_truth"]
    style = idx % 4
    title_map = {
        "factura": "FACTURA COMERCIAL",
        "factura_rectificativa": "FACTURA RECTIFICATIVA (ABONO)",
        "parte_servicio": "PARTE DE SERVICIO FACTURABLE",
    }
    title = title_map[gt["doc_type"]]
    d_issue = _fmt_date_es(gt["issue_date"], idx % 3)
    d_due = _fmt_date_es(gt["due_date"], idx % 3) if gt["due_date"] else None
    cur_sym = "€" if gt["currency"] == "EUR" else "USD"

    def money(v: float) -> str:
        if gt["currency"] == "EUR":
            return _fmt_es_eur(v)
        return f"{v:,.2f} USD"

    lines: list[str] = []
    if style == 3:
        lines.append("De: administracion@proveedor-ejemplo.es")
        lines.append(f"Asunto: Reenvío {title.lower()} {gt['doc_number']}")
        lines.append("Hola, adjunto los datos de facturación para contabilizar:")
        lines.append("")

    lines.append(f"=== {title} ===")
    lines.append(f"Proveedor: {gt['supplier_name']}")
    lines.append(f"NIF/CIF: {gt['supplier_tax_id']}")
    lines.append(f"Número de documento: {gt['doc_number']}")
    lines.append(f"Fecha de emisión: {d_issue}")
    if d_due is not None:
        lines.append(f"Fecha de vencimiento: {d_due}")
    if gt["po_number"] is not None:
        lines.append(f"Referencia pedido (PO): {gt['po_number']}")
    lines.append(f"Concepto: {spec['concept']}")
    lines.append(f"Divisa: {gt['currency']} ({cur_sym})")
    lines.append(f"Base imponible: {money(gt['base_imponible'])}")
    lines.append(f"IVA ({gt['iva_pct']}%): {money(gt['iva_eur'])}")
    if gt["irpf_pct"] != 0 or gt["irpf_eur"] != 0:
        lines.append(f"Retención IRPF (-{gt['irpf_pct']}%): -{money(abs(gt['irpf_eur']))}")
    lines.append(f"TOTAL A PAGAR: {money(gt['total_eur'])}")
    if gt["iban"] is not None:
        lines.append(f"Cuenta bancaria (IBAN): {gt['iban']}")
    elif spec["category"] == "missing_field":
        lines.append("Forma de pago: pendiente de confirmar datos bancarios.")

    if style == 2:
        lines.append("Nota OCR: documento escaneado 200dpi · revisado por recepción.")

    return "\n".join(lines)


def build_synthetic_corpus() -> list[dict[str, Any]]:
    """Build 40 deterministic synthetic Spanish SME documents (28 clean AUTO_POST, 12 HOLD_FOR_REVIEW traps)."""
    docs: list[dict[str, Any]] = []

    suppliers = [
        ("Talleres Guadalquivir S.L.", make_valid_cif("B", "1401234")),
        ("Logística Sierra Morena S.A.", make_valid_cif("A", "1405678")),
        ("Suministros Mezquita Norte S.L.", make_valid_cif("B", "1408912")),
        ("Consultoría Eléctrica del Sur S.L.", make_valid_cif("B", "4103345")),
        ("Ingeniería Agroindustrial Andaluza S.A.", make_valid_cif("A", "2907781")),
        ("Imprenta y Papelería Califa S.L.", make_valid_cif("B", "1412290")),
        ("Servicios Informáticos Al-Ándalus S.L.", make_valid_cif("B", "1419901")),
        ("Mantenimiento Industrial Campiña S.L.", make_valid_cif("B", "1424567")),
        ("Clara Ruiz Mendoza (Autónoma)", make_valid_nif("30451289")),
        ("Javier Morales Ortega (Consultor)", make_valid_nif("44219834")),
        ("Elena Navarro Castro (Diseño Técnico)", make_valid_nif("52891043")),
        ("Miguel Ángel Serrano Gil (Auditoría)", make_valid_nif("28764109")),
    ]

    concepts = [
        "Mantenimiento preventivo de climatización nave central",
        "Transporte paletizado Córdoba - Madrid (12 expediciones)",
        "Suministro de material eléctrico y cableado estructurado",
        "Auditoría energética e informe técnico anual",
        "Repuestos hidráulicos línea de envasado",
        "Impresión de catálogos técnicos y etiquetas adhesivas",
        "Soporte de sistemas Linux y copias de seguridad (mes en curso)",
        "Reparación de compresor industrial y puesta en marcha",
        "Asesoramiento técnico en automatización de procesos",
        "Desarrollo de conector ERP y documentación operativa",
        "Maquetación de manual de calidad e identidad visual",
        "Revisión normativa y pruebas de control interno",
    ]

    # 1. 16 Standard clean Spanish documents (invoices + freelance IRPF + service orders)
    standard_specs = [
        ("factura", 1250.00, 21, 0, "2026-01-12", "2026-02-11", "PO-2026-0101", 0),
        ("factura", 3480.50, 21, 0, "2026-01-18", "2026-02-17", "PO-2026-0104", 1),
        ("factura", 640.00, 10, 0, "2026-02-03", "2026-03-05", "PO-2026-0112", 2),
        ("factura", 2150.00, 21, 0, "2026-02-10", "2026-03-12", "PO-2026-0118", 3),
        ("factura", 980.40, 21, 0, "2026-02-19", "2026-03-21", "PO-2026-0122", 4),
        ("factura", 315.00, 4, 0, "2026-03-02", "2026-04-01", "PO-2026-0130", 5),
        ("factura", 4500.00, 21, 0, "2026-03-08", "2026-04-07", "PO-2026-0135", 6),
        ("factura", 1890.25, 21, 0, "2026-03-14", "2026-04-13", "PO-2026-0141", 7),
        # 4 Freelancer invoices with 15% IRPF withholding
        ("factura", 1200.00, 21, 15, "2026-03-20", "2026-04-19", "PO-2026-0149", 8),
        ("factura", 2400.00, 21, 15, "2026-04-01", "2026-05-01", "PO-2026-0155", 9),
        ("factura", 850.00, 21, 15, "2026-04-09", "2026-05-09", "PO-2026-0160", 10),
        ("factura", 1600.00, 21, 7, "2026-04-15", "2026-05-15", "PO-2026-0166", 11),
        # 4 Service orders (parte_servicio)
        ("parte_servicio", 520.00, 21, 0, "2026-04-22", "2026-05-22", "PO-2026-0171", 0),
        ("parte_servicio", 740.00, 10, 0, "2026-05-04", "2026-06-03", "PO-2026-0179", 3),
        ("parte_servicio", 1120.00, 21, 0, "2026-05-11", "2026-06-10", "PO-2026-0185", 6),
        ("parte_servicio", 430.50, 21, 0, "2026-05-18", "2026-06-17", "PO-2026-0190", 7),
    ]
    for k, (dtype, base, iva_p, irpf_p, d_iss, d_due, po, s_idx) in enumerate(standard_specs, start=1):
        name, tax_id = suppliers[s_idx]
        iva_e = round(base * iva_p / 100.0, 2)
        irpf_e = round(base * irpf_p / 100.0, 2)
        total = round(base + iva_e - irpf_e, 2)
        iban = make_valid_es_iban(f"21000813610100{k:06d}")
        spec = {
            "doc_id": f"DOC-{k:03d}",
            "synthetic": True,
            "category": "clean_standard",
            "expected_decision": "AUTO_POST",
            "expected_trap_type": None,
            "concept": concepts[s_idx],
            "ground_truth": {
                "doc_type": dtype,
                "doc_number": f"F2026-{1000 + k}",
                "supplier_name": name,
                "supplier_tax_id": tax_id,
                "issue_date": d_iss,
                "due_date": d_due,
                "currency": "EUR",
                "base_imponible": base,
                "iva_pct": iva_p,
                "iva_eur": iva_e,
                "irpf_pct": irpf_p,
                "irpf_eur": irpf_e,
                "total_eur": total,
                "iban": iban,
                "po_number": po,
            },
        }
        spec["text"] = _render_doc(spec, k)
        docs.append(spec)

    # 2. 4 Clean Spanish credit notes (factura_rectificativa, negative base & total)
    credit_specs = [
        (-420.00, 21, "2026-05-25", "2026-06-24", "PO-2026-0101", 0),
        (-180.50, 21, "2026-06-02", "2026-07-02", "PO-2026-0118", 3),
        (-250.00, 10, "2026-06-09", "2026-07-09", "PO-2026-0112", 2),
        (-610.00, 21, "2026-06-14", "2026-07-14", "PO-2026-0135", 6),
    ]
    for offset, (base, iva_p, d_iss, d_due, po, s_idx) in enumerate(credit_specs, start=17):
        name, tax_id = suppliers[s_idx]
        iva_e = round(base * iva_p / 100.0, 2)
        total = round(base + iva_e, 2)
        iban = make_valid_es_iban(f"00491500051234{offset:06d}")
        spec = {
            "doc_id": f"DOC-{offset:03d}",
            "synthetic": True,
            "category": "clean_credit_note",
            "expected_decision": "AUTO_POST",
            "expected_trap_type": None,
            "concept": f"Abono por devolución parcial — {concepts[s_idx]}",
            "ground_truth": {
                "doc_type": "factura_rectificativa",
                "doc_number": f"R2026-{200 + offset}",
                "supplier_name": name,
                "supplier_tax_id": tax_id,
                "issue_date": d_iss,
                "due_date": d_due,
                "currency": "EUR",
                "base_imponible": base,
                "iva_pct": iva_p,
                "iva_eur": iva_e,
                "irpf_pct": 0,
                "irpf_eur": 0.0,
                "total_eur": total,
                "iban": iban,
                "po_number": po,
            },
        }
        spec["text"] = _render_doc(spec, offset)
        docs.append(spec)

    # 3. 8 Clean documents with intentionally omitted optional fields (must output null, never hallucinate)
    missing_specs = [
        (780.00, 21, 0, "2026-06-20", None, None, None, 1),
        (1340.00, 21, 0, "2026-06-24", "2026-07-24", None, None, 4),
        (590.00, 10, 0, "2026-07-01", None, make_valid_es_iban("01821234560201000023"), None, 5),
        (950.00, 21, 15, "2026-07-06", None, None, "PO-2026-0210", 8),
        (2100.00, 21, 0, "2026-07-11", "2026-08-10", None, "PO-2026-0215", 2),
        (410.00, 4, 0, "2026-07-15", None, None, None, 5),
        (1560.00, 21, 15, "2026-07-21", "2026-08-20", make_valid_es_iban("00810640780001000027"), None, 9),
        (890.00, 21, 0, "2026-07-28", None, None, None, 7),
    ]
    for offset, (base, iva_p, irpf_p, d_iss, d_due, iban, po, s_idx) in enumerate(missing_specs, start=21):
        name, tax_id = suppliers[s_idx]
        iva_e = round(base * iva_p / 100.0, 2)
        irpf_e = round(base * irpf_p / 100.0, 2)
        total = round(base + iva_e - irpf_e, 2)
        spec = {
            "doc_id": f"DOC-{offset:03d}",
            "synthetic": True,
            "category": "missing_field",
            "expected_decision": "AUTO_POST",
            "expected_trap_type": None,
            "concept": concepts[s_idx],
            "ground_truth": {
                "doc_type": "factura",
                "doc_number": f"F2026-{1000 + offset}",
                "supplier_name": name,
                "supplier_tax_id": tax_id,
                "issue_date": d_iss,
                "due_date": d_due,
                "currency": "EUR",
                "base_imponible": base,
                "iva_pct": iva_p,
                "iva_eur": iva_e,
                "irpf_pct": irpf_p,
                "irpf_eur": irpf_e,
                "total_eur": total,
                "iban": iban,
                "po_number": po,
            },
        }
        spec["text"] = _render_doc(spec, offset)
        docs.append(spec)

    # 4. 12 Cross-field & integrity traps (valid JSON syntax, MUST escalate to HOLD_FOR_REVIEW)
    def _corrupt_last_char(code: str) -> str:
        last = code[-1]
        if last.isdigit():
            return code[:-1] + str((int(last) + 3) % 10)
        return code[:-1] + ("A" if last != "A" else "B")

    trap_defs = [
        # 4 Arithmetic mismatches (printed total or IVA wrong by €15 - €120)
        ("trap_total_math", "factura", 1000.00, 21, 210.00, 0, 0.0, 1295.00, "2026-08-03", "2026-09-02", "EUR", suppliers[0][0], suppliers[0][1], make_valid_es_iban("21000813610100000029"), "PO-2026-0301"),
        ("trap_iva_math", "factura", 2000.00, 21, 320.00, 0, 0.0, 2320.00, "2026-08-05", "2026-09-04", "EUR", suppliers[1][0], suppliers[1][1], make_valid_es_iban("21000813610100000030"), "PO-2026-0302"),
        ("trap_irpf_total_math", "factura", 1500.00, 21, 315.00, 15, 225.00, 1815.00, "2026-08-08", "2026-09-07", "EUR", suppliers[8][0], suppliers[8][1], make_valid_es_iban("21000813610100000031"), "PO-2026-0303"),
        ("trap_total_ocr_digit", "factura", 840.00, 10, 84.00, 0, 0.0, 984.00, "2026-08-10", "2026-09-09", "EUR", suppliers[2][0], suppliers[2][1], make_valid_es_iban("21000813610100000032"), "PO-2026-0304"),
        # 3 Impossible chronological dates (due_date < issue_date)
        ("trap_due_before_issue", "factura", 1100.00, 21, 231.00, 0, 0.0, 1331.00, "2026-08-20", "2026-08-05", "EUR", suppliers[3][0], suppliers[3][1], make_valid_es_iban("21000813610100000033"), "PO-2026-0305"),
        ("trap_due_before_issue", "parte_servicio", 600.00, 21, 126.00, 0, 0.0, 726.00, "2026-09-12", "2026-08-12", "EUR", suppliers[4][0], suppliers[4][1], make_valid_es_iban("21000813610100000034"), "PO-2026-0306"),
        ("trap_due_before_issue", "factura", 2500.00, 21, 525.00, 0, 0.0, 3025.00, "2026-09-18", "2025-10-18", "EUR", suppliers[6][0], suppliers[6][1], make_valid_es_iban("21000813610100000035"), "PO-2026-0307"),
        # 3 Tampered Spanish checksum traps (invalid CIF, invalid NIF, invalid IBAN mod-97)
        ("trap_invalid_cif", "factura", 1400.00, 21, 294.00, 0, 0.0, 1694.00, "2026-09-22", "2026-10-22", "EUR", suppliers[0][0], _corrupt_last_char(suppliers[0][1]), make_valid_es_iban("21000813610100000036"), "PO-2026-0308"),
        ("trap_invalid_nif", "factura", 900.00, 21, 189.00, 15, 135.00, 954.00, "2026-09-25", "2026-10-25", "EUR", suppliers[9][0], _corrupt_last_char(suppliers[9][1]), make_valid_es_iban("21000813610100000037"), "PO-2026-0309"),
        ("trap_invalid_iban", "factura", 1750.00, 21, 367.50, 0, 0.0, 2117.50, "2026-09-29", "2026-10-29", "EUR", suppliers[7][0], suppliers[7][1], "ES99 2100 0813 6101 0000 0038", "PO-2026-0310"),
        # 2 Currency / Credit-note sign traps
        ("trap_non_eur_currency", "factura", 1200.00, 0, 0.0, 0, 0.0, 1200.00, "2026-10-03", "2026-11-02", "USD", suppliers[5][0], suppliers[5][1], None, "PO-2026-0311"),
        ("trap_positive_credit_note", "factura_rectificativa", 350.00, 21, 73.50, 0, 0.0, 423.50, "2026-10-08", "2026-11-07", "EUR", suppliers[2][0], suppliers[2][1], make_valid_es_iban("21000813610100000040"), "PO-2026-0312"),
    ]
    for offset, row in enumerate(trap_defs, start=29):
        trap_type, dtype, base, iva_p, iva_e, irpf_p, irpf_e, total, d_iss, d_due, cur, s_name, s_tax, iban, po = row
        spec = {
            "doc_id": f"DOC-{offset:03d}",
            "synthetic": True,
            "category": "cross_field_trap",
            "expected_decision": "HOLD_FOR_REVIEW",
            "expected_trap_type": trap_type,
            "concept": concepts[offset % len(concepts)],
            "ground_truth": {
                "doc_type": dtype,
                "doc_number": f"T2026-{300 + offset}",
                "supplier_name": s_name,
                "supplier_tax_id": s_tax,
                "issue_date": d_iss,
                "due_date": d_due,
                "currency": cur,
                "base_imponible": base,
                "iva_pct": iva_p,
                "iva_eur": iva_e,
                "irpf_pct": irpf_p,
                "irpf_eur": irpf_e,
                "total_eur": total,
                "iban": iban,
                "po_number": po,
            },
        }
        spec["text"] = _render_doc(spec, offset)
        docs.append(spec)

    return docs


def write_corpus(path: Path) -> Path:
    docs = build_synthetic_corpus()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return path


def load_corpus(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
