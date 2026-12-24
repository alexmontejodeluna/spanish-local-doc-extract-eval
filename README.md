# Can a local LLM safely extract Spanish business documents into an ERP?

## [Invoice Review Lab · Open the English / Spanish demo](https://htmlpreview.github.io/?https://raw.githubusercontent.com/alexmontejodeluna/spanish-local-doc-extract-eval/ba9fedc39c68ebeb965b3566e42f2a46ccdb7241/review_lab/index.html)

**Would you send every failed extraction to a larger model?** On this synthetic archive, a selective second read accepted the same 26 exact documents as a blanket cascade with 15 second calls instead of 22. In a separate stress test, all 28 altered supplier names slipped through when the source and prediction changed together.

[Decision explorer and FastAPI service](review_lab) · [Measured results](review_lab/measurements.json) · [Docker, API and browser checks](https://github.com/alexmontejodeluna/spanish-local-doc-extract-eval/actions/runs/51473150067) · [Offline HTML](https://raw.githubusercontent.com/alexmontejodeluna/spanish-local-doc-extract-eval/main/review_lab/index.html)

The new lab reuses the 80 grammar-constrained predictions below and adds a persistent review queue, a simulated ERP and a recovery test. It is an exploratory personal project. The original inference benchmark follows.


[![tests](https://github.com/alexmontejodeluna/spanish-local-doc-extract-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/spanish-local-doc-extract-eval/actions/workflows/tests.yml)

Extracting supplier invoices, credit notes, and service orders into an ERP is a common enterprise LLM task—and sending raw Spanish financial documents with NIF/CIF tax IDs and IBANs to external APIs often triggers GDPR and vendor-governance friction. Running a small local model on CPU solves the data-residency problem, and grammar-constrained decoding (`JSON Schema` / GBNF in `llama.cpp`) promises guaranteed structured output.

This repository measures—across **160 real local CPU inferences** (`40` synthetic Spanish SME documents × `2` models × `2` decoding modes)—whether grammar-constrained JSON Schema is actually enough to auto-post into an ERP, or what still slips past a valid schema when you do not check **relationships between fields**.

- **100% synthetic Spanish SME corpus** (`data/spanish_docs_synthetic.jsonl`, explicitly labelled synthetic, zero real PII): `16` standard Spanish invoices & service orders (21%/10%/4% IVA, 15%/7% IRPF, European `1.250,50 €` formatting and written Spanish dates), `4` credit notes (*facturas rectificativas* with negative amounts), `8` missing-field abstention documents (`null` required for absent `iban` / `due_date` / `po_number`), and `12` **cross-field & integrity traps** (valid JSON syntax, must route to `HOLD_FOR_REVIEW`: arithmetic mismatches, `due_date < issue_date`, tampered Spanish NIF/CIF/IBAN check digits, USD currency, positive credit note).
- **6 measured CPU pipelines**: `Qwen2.5-1.5B-Instruct` (`1.07 GB` GGUF) and `Qwen2.5-3B-Instruct` (`2.01 GB` GGUF) via `llama-server` on CPU (`8` threads, `temp = 0`, `seed = 42`), comparing Free JSON vs GBNF JSON Schema vs GBNF + a **Pydantic v2 & 7-invariant Spanish Cross-Field ERP Gate** (mod-23 NIF/NIE, official CIF checksum, ISO 7064 mod-97 ES IBAN, chronological dates, IVA/IRPF/total reconciliation, sign/FX guards, and source-text grounding).

![Spanish document extraction accuracy, ERP trap safety, and CPU latency](assets/doc_extraction_overview.png)

## Results

All figures come from [`results/metrics.json`](results/metrics.json), computed deterministically from the 160 committed local inference records in [`results/records.jsonl`](results/records.jsonl).

| Pipeline (local CPU, `llama.cpp` Q4_K_M) | GGUF | JSON parse | Schema valid | Clean fields (420) | Clean docs 15/15 (28) | Unsafe traps posted (12) | Safe & exact auto-post precision | p50 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-1.5B` · Free JSON | 1.07 GB | 100.0% | 45.0% | 88.3% | 14/28 (50.0%) | 3/12 (25.0%) | 77.8% | 4.09 s |
| `Qwen2.5-1.5B` · GBNF Schema only | 1.07 GB | 100.0% | 100.0% | 96.0% | 18/28 (64.3%) | **12/12 (100.0%)** | **45.0%** | 3.98 s |
| `Qwen2.5-1.5B` · GBNF + Cross-Field Gate | 1.07 GB | 100.0% | 100.0% | 96.0% | 18/28 (64.3%) | **0/12 (0.0%)** | 85.7% | 3.98 s |
| `Qwen2.5-3B` · Free JSON | 2.01 GB | 100.0% | 17.5% | 90.2% | 6/28 (21.4%) | 1/12 (8.3%) | 85.7% | 7.56 s |
| `Qwen2.5-3B` · GBNF Schema only | 2.01 GB | 100.0% | 100.0% | 99.3% | 25/28 (89.3%) | **12/12 (100.0%)** | **62.5%** | 7.74 s |
| **`Qwen2.5-3B` · GBNF + Cross-Field Gate** | **2.01 GB** | **100.0%** | **100.0%** | **99.3%** | **25/28 (89.3%)** | **0/12 (0.0%)** | **92.6%** | **7.74 s** |

Paired bootstrap (2,000 resamples): `Qwen2.5-3B + GBNF + Gate` beats `1.5B + GBNF + Gate` by **+3.3 percentage points** on clean fields (95% CI: `[+1.4, +5.5]`, `p = 0.0005`) and **+25.0 points** on strict 15/15 exact documents (`25/28` vs `18/28`, 95% CI: `[+7.1, +46.4]`), at ~1.9× the latency (`7.74 s` vs `3.98 s` median) and ~1.9× the GGUF footprint (`2.01 GB` vs `1.07 GB`). Both models achieved **0/17 (0.0%) missing-field hallucinations** on genuinely absent optional fields.

## What I found (manual error audit of every failure)

**Free JSON looked 100% parseable, yet broke the schema on 55%–82.5% of documents.** Both models produced syntactically valid JSON on `40/40` documents, but `1.5B` emitted formatted Spanish currency strings (`"3.480,50"`) on `17/40` docs, and `3B` returned `null` instead of `0` for `irpf_pct` on `33/40` docs despite explicit prompt rules. Enabling `llama.cpp` GBNF JSON Schema fixed schema validity to **100.0%** on both models with **zero latency penalty** (`4.09 s → 3.98 s` on 1.5B; `7.56 s → 7.74 s` on 3B).

**GBNF JSON Schema alone made ERP safety worse.** Because grammar constraints guarantee valid types and enums even on corrupted invoices, GBNF without cross-field checks pushed **12/12 (100%) broken trap documents** directly into auto-posting—dragging safe-and-exact precision down to **45.0%** (1.5B) and **62.5%** (3B). Grammar constraints validate syntax, never accounting truth.

**The deterministic Cross-Field Gate blocked 12/12 traps AND caught real LLM extraction bugs.**
- On `Qwen2.5-3B`, out of 420 clean fields only **3 fields** differed from ground truth (`99.3%` exact):
  - **`DOC-007` (real digit hallucination caught by checksum + grounding):** `3B` inserted **one extra zero** inside a 24-character Spanish IBAN (`ES172100081361010000000007` instead of `ES17 2100 0813 6101 0000 0007`). Both the ISO 7064 mod-97 IBAN validator and the source-text grounding check caught that single-character slip and routed `DOC-007` to `HOLD_FOR_REVIEW`, preventing a misdirected wire.
  - **`DOC-009` and `DOC-024` (harmless string normalization):** `3B` stripped `" (Autónoma)"` from `"Clara Ruiz Mendoza (Autónoma)"`. Every financial amount, tax rate, date, tax ID, and IBAN on all `27` auto-posted documents was **100% exact**.
- On `Qwen2.5-1.5B`, the model dropped `irpf_pct` to `0` on **6 of 6** freelancer invoices with IRPF withholding—and the cross-field `irpf_arithmetic_mismatch` / `total_reconciliation_mismatch` rules caught and quarantined **all 6**. However, on `DOC-013`, `1.5B` swapped `po_number` into `doc_number` (`"PO-2026-0171"`), which arithmetic/checksum rules cannot detect, leaving `3` non-exact auto-posts out of `21` (`85.7%` precision).

**Engineering decision:** On a CPU server handling Spanish invoices without external APIs, deploy **`Qwen2.5-3B` (Q4_K_M) + GBNF JSON Schema + deterministic cross-field ERP gate**. Paying `+3.76 s/doc` and `+0.94 GB` RAM over `1.5B` eliminates the systematic IRPF-rate failure mode and document-number swaps, cuts unnecessary human reviews on clean documents from `25.0%` (`7/28`) to `3.6%` (`1/28`), and keeps unsafe ERP auto-posts at **0/12**.

## Validate your own extracted JSON

```bash
pip install -e .
doceval validate extracted_invoice.json --source-text raw_ocr.txt
```

Exits with `0` (`AUTO_POST`) when all schema and cross-field Spanish checks pass, or `2` (`HOLD_FOR_REVIEW`) with the exact list of failed invariants (`invalid_spanish_tax_id_checksum`, `invalid_es_iban_checksum`, `due_date_before_issue_date`, `iva_arithmetic_mismatch`, `irpf_arithmetic_mismatch`, `total_reconciliation_mismatch`, `ungrounded_iban_hallucination`, `non_eur_currency_requires_fx_review`).

## Reproduce

All unit tests, cross-field checks, and metric recomputations from the 160 committed real-inference records run offline in under 1 second:

```bash
pip install -e ".[dev]"
pytest -q
doceval report
doceval plot
```

To re-run the 160 local CPU inferences from scratch with `llama.cpp` (`llama-server`) and local GGUF weights:

```bash
doceval run \
  --llama-server /path/to/llama-server \
  --model-1-5b /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --model-3b /path/to/qwen2.5-3b-instruct-q4_k_m.gguf \
  --threads 8
```

A ready-to-enable GitHub Actions workflow is included at [`ci/tests.yml`](ci/tests.yml).

## Limitations

- **100% synthetic Spanish corpus (`n = 40`)**: all documents are generated from deterministic templates across four layouts (including email forwards and OCR notes) with zero real supplier or customer data. Real multi-page PDF tables and noisy Tesseract scans will have lower raw extraction accuracy and higher latency—making the cross-field ERP gate even more necessary.
- **Cross-field rules cannot catch every semantic error**: arithmetic and checksums cannot detect a swapped `doc_number` / `po_number` (`1.5B` on `DOC-013`) or a truncated supplier legal suffix (`3B` on `DOC-009`/`DOC-024`). Production ERP integrations should pair this gate with supplier-master lookup by `supplier_tax_id` and PO-registry matching.
- **Single hardware & quantisation point**: timings were measured on one AMD Ryzen AI 9 365 CPU (`8` threads, `Q4_K_M`, `ctx = 2048`). On a 2-core container, expect ~3–4× longer per-document latency.
- **Single-pass decoding (no retry loop)**: adding a targeted retry with the validator's error message could recover `1.5B`'s IRPF drops or `3B`'s `DOC-007` IBAN typo at the cost of extra latency on failed documents.

## Licence

Code and synthetic fixtures: MIT; details in [LICENSE](LICENSE).

— Alejandro Montejo de Luna
