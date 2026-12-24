"""Replay decisions from archived model outputs. No label enters route()."""
from __future__ import annotations

import json
import random
import re
import statistics
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from .validators import normalize_alnum, validate_extraction

ROOT = Path(__file__).resolve().parents[2]
SMALL, LARGE = "qwen2.5-1.5b", "qwen2.5-3b"
POLICIES = ("schema", "small", "large", "evidence", "cascade", "selective", "consensus", "strict")
MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()
LABELS = {
    "doc_number": "Número de documento", "issue_date": "Fecha de emisión",
    "due_date": "Fecha de vencimiento", "supplier_tax_id": "NIF/CIF",
    "po_number": "Referencia pedido (PO)", "iban": "Cuenta bancaria (IBAN)",
    "total_eur": "TOTAL A PAGAR", "base_imponible": "Base imponible",
}
MONEY = {"base_imponible", "total_eur", "iva_eur", "irpf_eur"}
IDS = {"doc_number", "supplier_tax_id", "iban", "po_number"}


def canonical(field: str, value: Any) -> Any:
    if value is None:
        return None
    if field in IDS:
        return normalize_alnum(str(value))
    if field in MONEY:
        number = Decimal(str(value))
        if not number.is_finite() or number != number.quantize(Decimal("0.01")):
            raise ValueError("Invalid money")
        return int((abs(number) if field == "irpf_eur" else number) * 100)
    if field.endswith("_pct"):
        return Decimal(str(value))
    return " ".join(str(value).casefold().split())


def differences(record, reference):
    return [k for k, v in reference.items() if canonical(k, record.get(k)) != canonical(k, v)]


def parse_date(value):
    if " de " in value:
        day, month, year = value.casefold().split(" de ")
        return datetime(int(year), MONTHS.index(month) + 1, int(day)).date().isoformat()
    pattern = "%d/%m/%Y" if "/" in value else "%Y-%m-%d"
    return datetime.strptime(value, pattern).date().isoformat()


def evidence(record: dict, text: str, *, check_name=False) -> list[str]:
    """Fail closed on ambiguous supported labels. This is a fixed-template adapter."""
    reasons = []
    labels = LABELS | {"supplier_name": "Proveedor"} if check_name else LABELS
    for key, label in labels.items():
        hits = [s.partition(":")[2].strip() for s in text.splitlines()
                if s.partition(":")[0].strip().casefold() == label.casefold()]
        if not hits and key in ("iban", "po_number", "due_date") and record.get(key) is None:
            continue
        if len(hits) != 1 or not hits[0]:
            reasons.append("ambiguous:" + key)
            continue
        value = hits[0]
        try:
            if key.endswith("_date"):
                value = parse_date(value)
            elif key in MONEY:
                if not re.fullmatch(r"-?(?:\d{1,3}(?:\.\d{3})*|\d+),\d{2} €", value):
                    raise ValueError("Unknown format")
                value = value.removesuffix(" €").replace(".", "").replace(",", ".")
            matched = canonical(key, value) == canonical(key, record.get(key))
        except (ValueError, ArithmeticError):
            matched = False
        if not matched:
            reasons.append("source:" + key)
    return reasons


@dataclass(frozen=True)
class Prediction:
    record: dict
    seconds: float


@dataclass(frozen=True)
class Decision:
    record: dict
    calls: tuple[str, ...]
    seconds: float
    reasons: tuple[str, ...]
    first_reasons: tuple[str, ...] = ()

    @property
    def accepted(self):
        return not self.reasons


def route(text: str, predict, policy: str) -> Decision:
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    calls = []
    seconds = 0.0

    def read(model):
        nonlocal seconds
        calls.append(model)
        candidate = predict(model)
        seconds += candidate.seconds
        checked = validate_extraction(candidate.record, text)
        reasons = list(checked.failed_invariants)
        rec = checked.record or {}
        if policy == "schema" and checked.schema_valid:
            reasons = []
        if checked.schema_valid and policy in ("evidence", "cascade", "selective", "consensus", "strict"):
            reasons.extend(evidence(rec, text, check_name=policy in ("cascade", "selective", "strict")))
        return rec, reasons

    item, issues = read(LARGE if policy in ("large", "schema", "strict") else SMALL)
    first = tuple(issues)
    stop = {"due_date_before_issue_date", "invalid_spanish_tax_id_checksum",
            "invalid_es_iban_checksum", "non_eur_currency_requires_fx_review",
            "credit_note_must_be_negative", "non_credit_doc_must_be_positive"}
    retry = policy == "cascade" or (policy == "selective" and not stop.intersection(issues))
    if retry and issues:
        item, issues = read(LARGE)
    elif policy == "consensus":
        other, extra = read(LARGE)
        issues.extend(extra)
        if item and other:
            issues.extend("disagree:" + key for key in differences(item, other))
    return Decision(item, tuple(calls), seconds, tuple(dict.fromkeys(issues)), first)


def lines(name):
    return [json.loads(s) for s in (ROOT / name).read_text(encoding="utf-8-sig").splitlines() if s]


def corpus():
    docs = lines("data/spanish_docs_synthetic.jsonl")
    records = lines("results/records.jsonl")
    if len(docs) != 40 or len({d["doc_id"] for d in docs}) != 40 or not all(d["synthetic"] for d in docs):
        raise ValueError("Unexpected corpus")
    predictions = {}
    for r in records:
        if r["mode"] != "gbnf_schema":
            continue
        key = (r["doc_id"], r["model_key"])
        if key in predictions:
            raise ValueError("Duplicate prediction")
        predictions[key] = Prediction(json.loads(r["raw_output"]), r["latency_s"])
    if set(predictions) != {(d["doc_id"], m) for d in docs for m in (SMALL, LARGE)}:
        raise ValueError("Incomplete pairing")
    return docs, predictions


def score(doc, decision):
    trap = doc["expected_decision"] != "AUTO_POST"
    mismatch = differences(decision.record, doc["ground_truth"])
    return {
        "id": doc["doc_id"], "kind": doc["ground_truth"]["doc_type"],
        "trap": trap, "accepted": decision.accepted, "fields": mismatch,
        "bad": decision.accepted and (trap or bool(mismatch)),
        "model": decision.calls[-1], "calls": len(decision.calls),
        "seconds": round(decision.seconds, 4), "reasons": list(decision.reasons),
        "first": list(decision.first_reasons),
    }


def summarize(rows):
    accepted = sum(r["accepted"] for r in rows)
    bad = sum(r["bad"] for r in rows)
    return dict(auto=accepted, exact=accepted - bad, incorrect=bad,
                held=len(rows) - accepted, traps=sum(r["accepted"] and r["trap"] for r in rows),
                calls=sum(r["calls"] for r in rows), seconds=round(sum(r["seconds"] for r in rows), 2))


def stress(docs):
    """Interventions on exact clean fixtures. Keep these separate from model results."""
    counts = {}
    for d in docs:
        if d["expected_decision"] != "AUTO_POST":
            continue
        truth = d["ground_truth"]
        faults = {
            "document": {"doc_number": truth["po_number"] or "OTHER-PO"},
            "date": {"issue_date": "2025-01-02"},
            "total": {"total_eur": truth["total_eur"] + 5},
            "supplier_name": {"supplier_name": "Fabricated supplier"},
            "duplicate_label": {},
            "both_changed": {"supplier_name": "Fabricated supplier"},
        }
        for field, patch in faults.items():
            source = d["text"] + ("\nNúmero de documento: OTHER" if field == "duplicate_label" else "")
            if field == "both_changed":
                source = re.sub(r"(?m)^Proveedor: .*", "Proveedor: Fabricated supplier", source)
            base = validate_extraction(truth | patch, source)
            checks = counts.setdefault(field, dict(n=0, legacy_held=0, evidence_held=0, strict_held=0))
            checks["n"] += 1
            hold = base.decision != "AUTO_POST"
            checks["legacy_held"] += int(hold)
            checks["evidence_held"] += int(hold or bool(evidence(base.record, source)))
            checks["strict_held"] += int(hold or bool(evidence(base.record, source, check_name=True)))
    return counts


def uncertainty(baseline, candidate, draws=2000):
    # Positive means faster in the archived replay. Keep the two readings paired.
    diff = [a["seconds"] - b["seconds"] for a, b in zip(baseline, candidate, strict=True)]
    rng = random.Random(42)
    dist = sorted(statistics.mean(rng.choices(diff, k=len(diff))) for _ in range(draws))
    return [round(v, 3) for v in (dist[int(.025*draws)], statistics.mean(diff), dist[int(.975*draws)-1])]


def report():
    docs, predictions = corpus()
    runs = {}
    for policy in POLICIES:
        rows = []
        for doc in docs:
            def predict(model):
                return predictions[doc["doc_id"], model]
            rows.append(score(doc, route(doc["text"], predict, policy)))
        runs[policy] = {"summary": summarize(rows), "rows": rows}
    return {"runs": runs, "stress": stress(docs),
            "seconds_saved_per_doc": {k: uncertainty(runs["strict"]["rows"], runs[k]["rows"])
                                      for k in ("cascade", "selective")}}


if __name__ == "__main__":
    result = report()
    for name, run in result["runs"].items():
        print(name, run["summary"])
    print(result["seconds_saved_per_doc"], result["stress"])
