"""CLI for doceval: generate-corpus, run, evaluate, report, plot, validate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .benchmark import evaluate_records, run_model_modes
from .corpus import load_corpus, write_corpus
from .plot import generate_overview_plot
from .validators import validate_extraction


def _cmd_generate(args: argparse.Namespace) -> int:
    out = write_corpus(Path(args.output))
    print(f"Wrote 40 synthetic Spanish business documents to {out}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        write_corpus(corpus_path)
    docs = load_corpus(corpus_path)

    llama_bin = Path(args.llama_server)
    m15 = Path(args.model_1_5b)
    m3 = Path(args.model_3b)

    records: list[dict] = []
    print(f"Running real CPU inference with {m15.name} (free_json + gbnf_schema)...")
    records.extend(run_model_modes(docs, llama_bin, m15, "qwen2.5-1.5b", threads=args.threads))
    print(f"Running real CPU inference with {m3.name} (free_json + gbnf_schema)...")
    records.extend(run_model_modes(docs, llama_bin, m3, "qwen2.5-3b", threads=args.threads))

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    rec_path = res_dir / "records.jsonl"
    with rec_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics = evaluate_records(docs, records)
    met_path = res_dir / "metrics.json"
    met_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(records)} real-inference records to {rec_path} and metrics to {met_path}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    docs = load_corpus(Path(args.corpus))
    rec_path = Path(args.results_dir) / "records.jsonl"
    records = [json.loads(line) for line in rec_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics = evaluate_records(docs, records)
    met_path = Path(args.results_dir) / "metrics.json"
    met_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Recomputed {met_path} from {len(records)} committed records")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    met_path = Path(args.results_dir) / "metrics.json"
    if not met_path.exists():
        print(f"Missing {met_path}", file=sys.stderr)
        return 1
    m = json.loads(met_path.read_text(encoding="utf-8"))
    header = (
        f"{'Pipeline':38s} {'JSON':>6s} {'Schema':>7s} {'Fields':>7s} {'Docs28':>7s} "
        f"{'TrapsBad':>9s} {'SafePrec':>9s} {'p50s':>6s}"
    )
    print(header)
    print("-" * len(header))
    for p in m["pipelines"]:
        print(
            f"{p['label']:38s} {p['json_parse_rate']*100:5.1f}% {p['schema_valid_rate']*100:6.1f}% "
            f"{p['clean_field_exact_rate']*100:6.1f}% {p['clean_doc_exact_count']:2d}/{p['clean_docs_count']:2d}   "
            f"{p['unsafe_trap_autopost_count']:2d}/{p['trap_total']:2d}    "
            f"{p['autopost_safe_and_exact_precision']*100:8.1f}% {p['p50_latency_s']:6.2f}"
        )
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    out = generate_overview_plot(Path(args.results_dir) / "metrics.json", Path(args.output))
    print(f"Wrote chart: {out}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.extraction_json).read_text(encoding="utf-8"))
    source_text = Path(args.source_text).read_text(encoding="utf-8") if args.source_text else None
    outcome = validate_extraction(payload, source_text=source_text)
    out = {
        "schema_valid": outcome.schema_valid,
        "decision": outcome.decision,
        "failed_invariants": list(outcome.failed_invariants),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if outcome.decision == "AUTO_POST" else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="doceval",
        description="Local CPU Spanish business document extraction & cross-field ERP validation benchmark.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-corpus", help="Generate the 40 synthetic Spanish business documents.")
    p_gen.add_argument("--output", default="data/spanish_docs_synthetic.jsonl")
    p_gen.set_defaults(func=_cmd_generate)

    p_run = sub.add_parser("run", help="Run real local llama-server CPU inference across Qwen2.5 1.5B & 3B.")
    p_run.add_argument("--corpus", default="data/spanish_docs_synthetic.jsonl")
    p_run.add_argument("--results-dir", default="results")
    p_run.add_argument("--llama-server", required=True)
    p_run.add_argument("--model-1-5b", required=True)
    p_run.add_argument("--model-3b", required=True)
    p_run.add_argument("--threads", type=int, default=8)
    p_run.set_defaults(func=_cmd_run)

    p_eval = sub.add_parser("evaluate", help="Recompute metrics.json from committed records.jsonl.")
    p_eval.add_argument("--corpus", default="data/spanish_docs_synthetic.jsonl")
    p_eval.add_argument("--results-dir", default="results")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_rep = sub.add_parser("report", help="Print summary table from results/metrics.json.")
    p_rep.add_argument("--results-dir", default="results")
    p_rep.set_defaults(func=_cmd_report)

    p_plt = sub.add_parser("plot", help="Generate assets/doc_extraction_overview.png.")
    p_plt.add_argument("--results-dir", default="results")
    p_plt.add_argument("--output", default="assets/doc_extraction_overview.png")
    p_plt.set_defaults(func=_cmd_plot)

    p_val = sub.add_parser("validate", help="Validate an extracted JSON file against Spanish cross-field ERP rules.")
    p_val.add_argument("extraction_json", help="Path to extracted JSON document.")
    p_val.add_argument("--source-text", default=None, help="Optional raw document text for grounding check.")
    p_val.set_defaults(func=_cmd_validate)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
