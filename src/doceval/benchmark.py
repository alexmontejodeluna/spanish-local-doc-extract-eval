"""Real local CPU llama.cpp benchmark runner and reproducible evaluator."""

from __future__ import annotations

import json
import re
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests

from .validators import (
    EXTRACTION_JSON_SCHEMA,
    SpanishDocumentExtraction,
    normalize_alnum,
    validate_extraction,
)

SYSTEM_PROMPT = (
    "Eres un extractor de datos contables en español. Extrae los valores EXACTOS que aparecen en el documento "
    "sin recalcular ni inventar importes, fechas, IBAN ni referencias de pedido. "
    "Convierte importes al formato numérico estándar con punto decimal (ej. 1.250,50 € -> 1250.5) "
    "y fechas a YYYY-MM-DD. Si un campo opcional (due_date, iban, po_number) NO aparece en el texto, devuelve null. "
    "Para irpf_pct e irpf_eur usa 0 si no hay retención IRPF. Devuelve EXCLUSIVAMENTE un objeto JSON válido con las claves: "
    "doc_type (factura | factura_rectificativa | parte_servicio), doc_number, supplier_name, supplier_tax_id, "
    "issue_date, due_date, currency (EUR | USD), base_imponible, iva_pct, iva_eur, irpf_pct, irpf_eur, total_eur, iban, po_number."
)

EVAL_FIELDS = (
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
)
OPTIONAL_FIELDS = ("due_date", "iban", "po_number")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse raw JSON or a JSON block wrapped in markdown fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def fields_match(field: str, pred_val: Any, true_val: Any) -> bool:
    if true_val is None:
        if pred_val is None:
            return True
        if isinstance(pred_val, str) and pred_val.strip().lower() in ("", "null", "none", "n/a", "no consta", "-"):
            return True
        return False
    if pred_val is None:
        return False

    if field in ("base_imponible", "iva_eur", "irpf_eur", "total_eur"):
        try:
            pv = float(pred_val)
            tv = float(true_val)
            if field == "irpf_eur":
                return abs(abs(pv) - abs(tv)) <= 0.02
            return abs(pv - tv) <= 0.02
        except (TypeError, ValueError):
            return False

    if field in ("iva_pct", "irpf_pct"):
        try:
            return int(round(float(pred_val))) == int(true_val)
        except (TypeError, ValueError):
            return False

    if field in ("supplier_tax_id", "iban", "po_number", "doc_number"):
        return normalize_alnum(str(pred_val)) == normalize_alnum(str(true_val))

    return str(pred_val).strip().lower() == str(true_val).strip().lower()


def _wait_server_ready(base_url: str, timeout_s: float = 90.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            r = requests.get(f"{base_url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.4)
    raise TimeoutError(f"llama-server did not become healthy at {base_url} within {timeout_s}s")


def run_model_modes(
    docs: list[dict[str, Any]],
    llama_server_bin: Path,
    model_path: Path,
    model_key: str,
    threads: int = 8,
) -> list[dict[str, Any]]:
    """Run real local CPU llama.cpp inference in both `free_json` and `gbnf_schema` modes."""
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(llama_server_bin),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-t", str(threads),
        "-c", "2048",
        "-ngl", "0",
        "--seed", "42",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    records: list[dict[str, Any]] = []
    try:
        _wait_server_ready(base_url)
        session = requests.Session()
        gguf_mb = round(model_path.stat().st_size / (1024 * 1024), 1)

        for mode in ("free_json", "gbnf_schema"):
            for doc in docs:
                body: dict[str, Any] = {
                    "model": model_key,
                    "temperature": 0.0,
                    "seed": 42,
                    "max_tokens": 300,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": doc["text"]},
                    ],
                }
                if mode == "gbnf_schema":
                    body["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "spanish_document_extraction",
                            "strict": True,
                            "schema": EXTRACTION_JSON_SCHEMA,
                        },
                    }
                t0 = time.perf_counter()
                resp = session.post(f"{base_url}/v1/chat/completions", json=body, timeout=120.0)
                latency_s = time.perf_counter() - t0
                resp.raise_for_status()
                data = resp.json()
                raw_text = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                records.append({
                    "model_key": model_key,
                    "model_file": model_path.name,
                    "gguf_size_mb": gguf_mb,
                    "mode": mode,
                    "doc_id": doc["doc_id"],
                    "category": doc["category"],
                    "expected_decision": doc["expected_decision"],
                    "expected_trap_type": doc["expected_trap_type"],
                    "latency_s": round(latency_s, 4),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "raw_output": raw_text,
                })
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return records


def evaluate_records(docs: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact pipeline metrics, error taxonomies, and paired bootstrap tests from recorded inferences."""
    docs_by_id = {d["doc_id"]: d for d in docs}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault((r["model_key"], r["mode"]), []).append(r)

    pipeline_specs = [
        ("qwen1.5b_free", "Qwen2.5-1.5B · Free JSON", "qwen2.5-1.5b", "free_json", False),
        ("qwen1.5b_gbnf", "Qwen2.5-1.5B · GBNF Schema only", "qwen2.5-1.5b", "gbnf_schema", False),
        ("qwen1.5b_gbnf_gated", "Qwen2.5-1.5B · GBNF + Cross-Field Gate", "qwen2.5-1.5b", "gbnf_schema", True),
        ("qwen3b_free", "Qwen2.5-3B · Free JSON", "qwen2.5-3b", "free_json", False),
        ("qwen3b_gbnf", "Qwen2.5-3B · GBNF Schema only", "qwen2.5-3b", "gbnf_schema", False),
        ("qwen3b_gbnf_gated", "Qwen2.5-3B · GBNF + Cross-Field Gate", "qwen2.5-3b", "gbnf_schema", True),
    ]

    pipeline_results: list[dict[str, Any]] = []
    per_doc_exact_by_pipe: dict[str, list[int]] = {}
    per_field_exact_by_pipe: dict[str, list[int]] = {}
    trap_failure_breakdown: dict[str, dict[str, int]] = {}

    for pipe_id, label, model_key, mode, use_gate in pipeline_specs:
        recs = sorted(grouped[(model_key, mode)], key=lambda x: x["doc_id"])
        n_docs = len(recs)
        json_ok = 0
        schema_ok = 0

        clean_field_hits = 0
        clean_field_total = 0
        clean_doc_exact = 0
        clean_docs_count = 0

        missing_total = 0
        missing_hallucinated = 0

        trap_total = 0
        trap_unsafe_autopost = 0
        trap_caught_by_reason: dict[str, int] = {}

        clean_autopost = 0
        clean_autopost_exact = 0
        total_autopost = 0

        latencies = [float(r["latency_s"]) for r in recs]
        gguf_mb = float(recs[0]["gguf_size_mb"])

        doc_exact_vec: list[int] = []
        field_exact_vec: list[int] = []

        for r in recs:
            doc = docs_by_id[r["doc_id"]]
            gt = doc["ground_truth"]
            parsed = extract_json_object(r["raw_output"])
            if parsed is not None:
                json_ok += 1

            # Check Pydantic schema validity alone
            pyd_valid = False
            pyd_rec: dict[str, Any] | None = None
            if parsed is not None:
                try:
                    pyd_rec = SpanishDocumentExtraction.model_validate(parsed).model_dump()
                    pyd_valid = True
                    schema_ok += 1
                except Exception:
                    pyd_valid = False

            # Decision under this pipeline
            if use_gate:
                outcome = validate_extraction(parsed, source_text=doc["text"])
                decision = outcome.decision
                failed_rules = outcome.failed_invariants
                eval_obj = outcome.record
            else:
                decision = "AUTO_POST" if pyd_valid else "HOLD_FOR_REVIEW"
                failed_rules = () if pyd_valid else ("schema_or_json_invalid",)
                eval_obj = pyd_rec if pyd_valid else parsed

            if decision == "AUTO_POST":
                total_autopost += 1

            if doc["expected_decision"] == "AUTO_POST":
                clean_docs_count += 1
                all_ok = True
                for f in EVAL_FIELDS:
                    clean_field_total += 1
                    pred_v = eval_obj.get(f) if isinstance(eval_obj, dict) else None
                    ok = fields_match(f, pred_v, gt[f])
                    field_exact_vec.append(1 if ok else 0)
                    if ok:
                        clean_field_hits += 1
                    else:
                        all_ok = False
                    if f in OPTIONAL_FIELDS and gt[f] is None:
                        missing_total += 1
                        if not ok:
                            missing_hallucinated += 1
                doc_exact_vec.append(1 if all_ok else 0)
                if all_ok:
                    clean_doc_exact += 1
                if decision == "AUTO_POST":
                    clean_autopost += 1
                    if all_ok:
                        clean_autopost_exact += 1
            else:
                trap_total += 1
                if decision == "AUTO_POST":
                    trap_unsafe_autopost += 1
                else:
                    for rule in failed_rules:
                        trap_caught_by_reason[rule] = trap_caught_by_reason.get(rule, 0) + 1

        per_doc_exact_by_pipe[pipe_id] = doc_exact_vec
        per_field_exact_by_pipe[pipe_id] = field_exact_vec
        if use_gate:
            trap_failure_breakdown[pipe_id] = dict(sorted(trap_caught_by_reason.items(), key=lambda kv: -kv[1]))

        pipeline_results.append({
            "id": pipe_id,
            "label": label,
            "model": model_key,
            "mode": mode,
            "cross_field_gate": use_gate,
            "gguf_size_mb": gguf_mb,
            "n_docs": n_docs,
            "json_parse_rate": round(json_ok / n_docs, 4),
            "schema_valid_rate": round(schema_ok / n_docs, 4),
            "clean_field_exact_rate": round(clean_field_hits / clean_field_total, 4),
            "clean_field_hits": clean_field_hits,
            "clean_field_total": clean_field_total,
            "clean_doc_exact_rate": round(clean_doc_exact / clean_docs_count, 4),
            "clean_doc_exact_count": clean_doc_exact,
            "clean_docs_count": clean_docs_count,
            "missing_field_hallucination_rate": round(missing_hallucinated / missing_total, 4) if missing_total else 0.0,
            "missing_field_hallucinated": missing_hallucinated,
            "missing_field_total": missing_total,
            "trap_total": trap_total,
            "unsafe_trap_autopost_count": trap_unsafe_autopost,
            "unsafe_trap_autopost_rate": round(trap_unsafe_autopost / trap_total, 4),
            "clean_autopost_count": clean_autopost,
            "clean_autopost_rate": round(clean_autopost / clean_docs_count, 4),
            "total_autopost_count": total_autopost,
            "autopost_safe_and_exact_precision": round(clean_autopost_exact / total_autopost, 4) if total_autopost else 0.0,
            "p50_latency_s": round(float(np.percentile(latencies, 50)), 3),
            "p95_latency_s": round(float(np.percentile(latencies, 95)), 3),
            "mean_latency_s": round(float(np.mean(latencies)), 3),
        })

    # Paired bootstrap comparing 3B vs 1.5B on clean fields (420 fields) and clean docs (28 docs)
    rng = np.random.default_rng(0)
    f3 = np.array(per_field_exact_by_pipe["qwen3b_gbnf_gated"], dtype=float)
    f1 = np.array(per_field_exact_by_pipe["qwen1.5b_gbnf_gated"], dtype=float)
    diff_f = f3 - f1
    boot_f = np.array([diff_f[rng.integers(0, len(diff_f), size=len(diff_f))].mean() for _ in range(2000)])

    d3 = np.array(per_doc_exact_by_pipe["qwen3b_gbnf_gated"], dtype=float)
    d1 = np.array(per_doc_exact_by_pipe["qwen1.5b_gbnf_gated"], dtype=float)
    diff_d = d3 - d1
    boot_d = np.array([diff_d[rng.integers(0, len(diff_d), size=len(diff_d))].mean() for _ in range(2000)])

    return {
        "dataset": {
            "provenance": "100% synthetic Spanish SME business documents (no real PII)",
            "total_docs": len(docs),
            "clean_standard_docs": sum(1 for d in docs if d["category"] == "clean_standard"),
            "clean_credit_notes": sum(1 for d in docs if d["category"] == "clean_credit_note"),
            "clean_missing_field_docs": sum(1 for d in docs if d["category"] == "missing_field"),
            "cross_field_trap_docs": sum(1 for d in docs if d["category"] == "cross_field_trap"),
            "fields_per_doc": len(EVAL_FIELDS),
        },
        "pipelines": pipeline_results,
        "trap_caught_reasons": trap_failure_breakdown,
        "paired_bootstrap_3b_vs_1_5b_gbnf_gated": {
            "clean_field_exact_delta": round(float(diff_f.mean()), 4),
            "clean_field_ci95": [round(float(np.quantile(boot_f, 0.025)), 4), round(float(np.quantile(boot_f, 0.975)), 4)],
            "p_value_3b_beats_1_5b_fields": round(float(np.mean(boot_f <= 0.0)), 4),
            "clean_doc_exact_delta": round(float(diff_d.mean()), 4),
            "clean_doc_ci95": [round(float(np.quantile(boot_d, 0.025)), 4), round(float(np.quantile(boot_d, 0.975)), 4)],
            "n_resamples": 2000,
        },
    }
