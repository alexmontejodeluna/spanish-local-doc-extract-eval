"""Unit, cross-field invariant, CLI, and committed-inference reproducibility tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from doceval.benchmark import evaluate_records
from doceval.cli import main as cli_main
from doceval.corpus import build_synthetic_corpus, load_corpus
from doceval.validators import (
    make_valid_cif,
    make_valid_es_iban,
    make_valid_nif,
    validate_es_iban,
    validate_extraction,
    validate_spanish_tax_id,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_spanish_checksum_validators() -> None:
    cif = make_valid_cif("B", "1401234")
    nif = make_valid_nif("30451289")
    iban = make_valid_es_iban("21000813610100000001")

    assert validate_spanish_tax_id(cif)
    assert validate_spanish_tax_id(nif)
    assert validate_es_iban(iban)

    # Corrupt control characters -> must fail
    bad_cif = cif[:-1] + ("9" if cif[-1] != "9" else "8")
    bad_nif = nif[:-1] + ("Z" if nif[-1] != "Z" else "A")
    bad_iban = "ES99" + iban.replace(" ", "")[4:]
    assert not validate_spanish_tax_id(bad_cif)
    assert not validate_spanish_tax_id(bad_nif)
    assert not validate_es_iban(bad_iban)


def test_corpus_ground_truth_satisfies_expected_decisions() -> None:
    docs = build_synthetic_corpus()
    assert len(docs) == 40
    assert all(d["synthetic"] is True for d in docs)

    clean = [d for d in docs if d["expected_decision"] == "AUTO_POST"]
    traps = [d for d in docs if d["expected_decision"] == "HOLD_FOR_REVIEW"]
    assert len(clean) == 28
    assert len(traps) == 12

    for d in clean:
        out = validate_extraction(d["ground_truth"], source_text=d["text"])
        assert out.decision == "AUTO_POST", f"{d['doc_id']} failed unexpectedly: {out.failed_invariants}"

    for d in traps:
        out = validate_extraction(d["ground_truth"], source_text=d["text"])
        assert out.decision == "HOLD_FOR_REVIEW", f"Trap {d['doc_id']} ({d['expected_trap_type']}) escaped gate!"


def test_cross_field_gate_blocks_hallucinated_iban_even_when_checksum_valid() -> None:
    valid_iban = make_valid_es_iban("21000813610100000099")
    payload = {
        "doc_type": "factura",
        "doc_number": "F2026-9999",
        "supplier_name": "Proveedor Test S.L.",
        "supplier_tax_id": make_valid_cif("B", "1401234"),
        "issue_date": "2026-05-01",
        "due_date": "2026-06-01",
        "currency": "EUR",
        "base_imponible": 100.0,
        "iva_pct": 21,
        "iva_eur": 21.0,
        "irpf_pct": 0,
        "irpf_eur": 0.0,
        "total_eur": 121.0,
        "iban": valid_iban,
        "po_number": None,
    }
    source_without_iban = "FACTURA F2026-9999 Proveedor Test S.L. Base 100,00 € IVA 21% 21,00 € Total 121,00 €"
    out = validate_extraction(payload, source_text=source_without_iban)
    assert out.decision == "HOLD_FOR_REVIEW"
    assert "ungrounded_iban_hallucination" in out.failed_invariants


def test_cli_validate_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    docs = build_synthetic_corpus()
    clean_doc = docs[0]
    trap_doc = docs[-1]

    f_ok = tmp_path / "ok.json"
    f_bad = tmp_path / "bad.json"
    f_ok.write_text(json.dumps(clean_doc["ground_truth"]), encoding="utf-8")
    f_bad.write_text(json.dumps(trap_doc["ground_truth"]), encoding="utf-8")

    assert cli_main(["validate", str(f_ok)]) == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["decision"] == "AUTO_POST"

    assert cli_main(["validate", str(f_bad)]) == 2
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["decision"] == "HOLD_FOR_REVIEW"
    assert len(out_bad["failed_invariants"]) >= 1


def test_reproducibility_from_committed_real_inference_records() -> None:
    corpus_path = REPO_ROOT / "data" / "spanish_docs_synthetic.jsonl"
    records_path = REPO_ROOT / "results" / "records.jsonl"
    metrics_path = REPO_ROOT / "results" / "metrics.json"
    if not (corpus_path.exists() and records_path.exists() and metrics_path.exists()):
        pytest.skip("Benchmark records not generated yet")

    docs = load_corpus(corpus_path)
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    committed = json.loads(metrics_path.read_text(encoding="utf-8"))
    recomputed = evaluate_records(docs, records)

    assert len(records) == 160  # 40 docs x 2 models x 2 decoding modes
    assert recomputed["pipelines"] == committed["pipelines"]
    # Verify cross-field gate blocks 100% of cross-field traps for both gated pipelines
    for p in recomputed["pipelines"]:
        if p["cross_field_gate"]:
            assert p["unsafe_trap_autopost_count"] == 0
