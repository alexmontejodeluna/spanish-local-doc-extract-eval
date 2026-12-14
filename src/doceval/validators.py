"""Pydantic v2 schema, Spanish checksum validators (NIF/NIE/CIF/IBAN), and cross-field ERP gate."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

_NIF_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"
_CIF_CONTROL_LETTERS = "JABCDEFGHI"
_CIF_LETTER_ONLY_PREFIX = set("KPQRSW")
_CIF_DIGIT_ONLY_PREFIX = set("ABEH")
_CIF_VALID_PREFIX = set("ABCDEFGHJNPQRSUVW")


def normalize_alnum(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def make_valid_nif(digits7_or_8: str) -> str:
    d = re.sub(r"\D", "", digits7_or_8).zfill(8)[:8]
    return f"{d}{_NIF_LETTERS[int(d) % 23]}"


def make_valid_cif(prefix: str, digits7: str) -> str:
    p = prefix.upper()
    if p not in _CIF_VALID_PREFIX:
        raise ValueError(f"Invalid CIF prefix: {prefix}")
    d = re.sub(r"\D", "", digits7).zfill(7)[:7]
    even_sum = sum(int(d[i]) for i in (1, 3, 5))
    odd_sum = 0
    for i in (0, 2, 4, 6):
        dbl = int(d[i]) * 2
        odd_sum += dbl // 10 + dbl % 10
    control_digit = (10 - ((even_sum + odd_sum) % 10)) % 10
    if p in _CIF_LETTER_ONLY_PREFIX:
        ctrl = _CIF_CONTROL_LETTERS[control_digit]
    else:
        ctrl = str(control_digit)
    return f"{p}{d}{ctrl}"


def make_valid_es_iban(bban20: str) -> str:
    bban = re.sub(r"\D", "", bban20).zfill(20)[:20]
    # ES00 -> move to end -> E=14, S=28 -> 142800
    num = int(f"{bban}142800")
    check = 98 - (num % 97)
    raw = f"ES{check:02d}{bban}"
    return " ".join(raw[i : i + 4] for i in range(0, 24, 4))


def validate_spanish_tax_id(raw: str) -> bool:
    """Validate Spanish NIF, NIE, or CIF using official mod-23 / CIF checksum rules."""
    code = normalize_alnum(raw)
    if len(code) != 9:
        return False

    # NIF: 8 digits + control letter
    if re.fullmatch(r"\d{8}[A-Z]", code):
        return code[8] == _NIF_LETTERS[int(code[:8]) % 23]

    # NIE: X/Y/Z + 7 digits + control letter
    if re.fullmatch(r"[XYZ]\d{7}[A-Z]", code):
        lead = {"X": "0", "Y": "1", "Z": "2"}[code[0]]
        return code[8] == _NIF_LETTERS[int(lead + code[1:8]) % 23]

    # CIF: prefix letter + 7 digits + control char
    if re.fullmatch(r"[A-Z]\d{7}[0-9A-Z]", code) and code[0] in _CIF_VALID_PREFIX:
        digits = code[1:8]
        even_sum = sum(int(digits[i]) for i in (1, 3, 5))
        odd_sum = 0
        for i in (0, 2, 4, 6):
            dbl = int(digits[i]) * 2
            odd_sum += dbl // 10 + dbl % 10
        control_digit = (10 - ((even_sum + odd_sum) % 10)) % 10
        ctrl_d = str(control_digit)
        ctrl_l = _CIF_CONTROL_LETTERS[control_digit]
        if code[0] in _CIF_DIGIT_ONLY_PREFIX:
            return code[8] == ctrl_d
        if code[0] in _CIF_LETTER_ONLY_PREFIX:
            return code[8] == ctrl_l
        return code[8] in (ctrl_d, ctrl_l)

    return False


def validate_es_iban(raw: str) -> bool:
    """Validate Spanish IBAN (24 chars, starts with ES, ISO 7064 mod-97-10 == 1)."""
    code = normalize_alnum(raw)
    if len(code) != 24 or not code.startswith("ES") or not code[2:].isdigit():
        return False
    rearranged = code[4:] + code[:4]
    expanded = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return int(expanded) % 97 == 1


class SpanishDocumentExtraction(BaseModel):
    """Pydantic v2 contract for Spanish SME commercial document extraction."""

    model_config = ConfigDict(extra="ignore")

    doc_type: Literal["factura", "factura_rectificativa", "parte_servicio"]
    doc_number: str
    supplier_name: str
    supplier_tax_id: str
    issue_date: str
    due_date: str | None = None
    currency: Literal["EUR", "USD"]
    base_imponible: float
    iva_pct: int
    iva_eur: float
    irpf_pct: int = 0
    irpf_eur: float = 0.0
    total_eur: float
    iban: str | None = None
    po_number: str | None = None

    @field_validator("doc_number", "supplier_name", "supplier_tax_id")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Field must be non-empty")
        return s

    @field_validator("due_date", "iban", "po_number", mode="before")
    @classmethod
    def _empty_to_none(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a", "no consta", "-"):
            return None
        return v.strip() if isinstance(v, str) else v

    @field_validator("iva_pct")
    @classmethod
    def _valid_iva_rate(cls, v: int) -> int:
        if v not in (0, 4, 10, 21):
            raise ValueError(f"Unsupported Spanish IVA rate: {v}")
        return v

    @field_validator("irpf_pct")
    @classmethod
    def _valid_irpf_rate(cls, v: int) -> int:
        if v not in (0, 7, 15):
            raise ValueError(f"Unsupported Spanish IRPF rate: {v}")
        return v


EXTRACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "doc_type",
        "doc_number",
        "supplier_name",
        "supplier_tax_id",
        "issue_date",
        "due_date",
        "currency",
        "base_imponible",
        "iva_pct",
        "iva_eur",
        "irpf_pct",
        "irpf_eur",
        "total_eur",
        "iban",
        "po_number",
    ],
    "properties": {
        "doc_type": {"type": "string", "enum": ["factura", "factura_rectificativa", "parte_servicio"]},
        "doc_number": {"type": "string"},
        "supplier_name": {"type": "string"},
        "supplier_tax_id": {"type": "string"},
        "issue_date": {"type": "string"},
        "due_date": {"type": ["string", "null"]},
        "currency": {"type": "string", "enum": ["EUR", "USD"]},
        "base_imponible": {"type": "number"},
        "iva_pct": {"type": "integer", "enum": [0, 4, 10, 21]},
        "iva_eur": {"type": "number"},
        "irpf_pct": {"type": "integer", "enum": [0, 7, 15]},
        "irpf_eur": {"type": "number"},
        "total_eur": {"type": "number"},
        "iban": {"type": ["string", "null"]},
        "po_number": {"type": ["string", "null"]},
    },
}


@dataclass(frozen=True)
class ValidationOutcome:
    schema_valid: bool
    decision: Literal["AUTO_POST", "HOLD_FOR_REVIEW"]
    failed_invariants: tuple[str, ...]
    record: dict[str, Any] | None


def _parse_iso_date(raw: str) -> date | None:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw.strip()):
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        return None


def validate_extraction(
    payload: dict[str, Any] | None,
    source_text: str | None = None,
    tol_eur: float = 0.03,
) -> ValidationOutcome:
    """Validate an extracted dict against Pydantic v2 schema + 7 cross-field Spanish ERP invariants."""
    if not isinstance(payload, dict):
        return ValidationOutcome(False, "HOLD_FOR_REVIEW", ("invalid_json_object",), None)

    try:
        rec = SpanishDocumentExtraction.model_validate(payload)
    except ValidationError as exc:
        errs = tuple(sorted({f"schema:{e['loc'][0]}" for e in exc.errors() if e.get("loc")})) or ("schema_invalid",)
        return ValidationOutcome(False, "HOLD_FOR_REVIEW", errs, None)

    failures: list[str] = []

    # 1. Spanish NIF/NIE/CIF checksum
    if not validate_spanish_tax_id(rec.supplier_tax_id):
        failures.append("invalid_spanish_tax_id_checksum")

    # 2. Spanish IBAN mod-97 checksum (when present)
    if rec.iban is not None and not validate_es_iban(rec.iban):
        failures.append("invalid_es_iban_checksum")

    # 3. Date validity & chronological ordering (issue_date <= due_date)
    d_issue = _parse_iso_date(rec.issue_date)
    if d_issue is None:
        failures.append("invalid_issue_date")
    if rec.due_date is not None:
        d_due = _parse_iso_date(rec.due_date)
        if d_due is None:
            failures.append("invalid_due_date")
        elif d_issue is not None and d_due < d_issue:
            failures.append("due_date_before_issue_date")

    # 4. Cross-field tax math: base_imponible * iva_pct / 100 == iva_eur
    expected_iva = round(rec.base_imponible * rec.iva_pct / 100.0, 2)
    if abs(expected_iva - rec.iva_eur) > tol_eur:
        failures.append("iva_arithmetic_mismatch")

    # 5. Cross-field IRPF withholding math: base_imponible * irpf_pct / 100 == abs(irpf_eur)
    expected_irpf = round(abs(rec.base_imponible) * rec.irpf_pct / 100.0, 2)
    if abs(expected_irpf - abs(rec.irpf_eur)) > tol_eur:
        failures.append("irpf_arithmetic_mismatch")

    # 6. Cross-field total equation & credit-note sign / currency guard
    signed_irpf = -abs(rec.irpf_eur) if rec.base_imponible >= 0 else abs(rec.irpf_eur)
    expected_total = round(rec.base_imponible + rec.iva_eur + signed_irpf, 2)
    if abs(expected_total - rec.total_eur) > tol_eur:
        failures.append("total_reconciliation_mismatch")

    if rec.doc_type == "factura_rectificativa" and (rec.base_imponible >= 0 or rec.total_eur >= 0):
        failures.append("credit_note_must_be_negative")
    if rec.doc_type != "factura_rectificativa" and (rec.base_imponible <= 0 or rec.total_eur <= 0):
        failures.append("non_credit_doc_must_be_positive")
    if rec.currency != "EUR":
        failures.append("non_eur_currency_requires_fx_review")

    # 7. Grounding guard for optional identifiers (blocks hallucinated IBAN / PO numbers)
    if source_text is not None:
        norm_src = normalize_alnum(source_text)
        if rec.iban is not None and normalize_alnum(rec.iban) not in norm_src:
            failures.append("ungrounded_iban_hallucination")
        if rec.po_number is not None and normalize_alnum(rec.po_number) not in norm_src:
            failures.append("ungrounded_po_hallucination")

    decision: Literal["AUTO_POST", "HOLD_FOR_REVIEW"] = "AUTO_POST" if not failures else "HOLD_FOR_REVIEW"
    return ValidationOutcome(True, decision, tuple(failures), rec.model_dump())
