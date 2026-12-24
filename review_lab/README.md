# Invoice Review Lab

**When does a second model actually help?** A personal engineering project using 80 archived Qwen2.5 extractions of 40 synthetic Spanish business documents. The decision engine chooses whether to accept, ask a second model or hold the case for a human. A separate local service demonstrates what happens if a simulated ERP records an entry but loses its reply.

**[Open the bilingual dashboard](https://htmlpreview.github.io/?https://raw.githubusercontent.com/alexmontejodeluna/spanish-local-doc-extract-eval/ba9fedc39c68ebeb965b3566e42f2a46ccdb7241/review_lab/index.html)** · [Portable HTML](https://raw.githubusercontent.com/alexmontejodeluna/spanish-local-doc-extract-eval/main/review_lab/index.html) · [Results](measurements.json) · [Tested build and screenshots](https://github.com/alexmontejodeluna/spanish-local-doc-extract-eval/actions/runs/51473150067)

The online preview uses GitHub HTML Preview and a pinned revision. For an offline copy, save the portable HTML and open it directly. No API key, personal data or model download is needed. The dashboard replays results. The persistent queue is available only in the local service.

## A 60-second walkthrough

1. Select **3B strict** and document **07**. The larger model added a digit to an account number. The checksum and source checks catch it. **Selective** accepts the smaller model’s correct extraction.
2. Select **1.5B rules** and document **13**. A purchase order number appears in the document-number field. The arithmetic still works. **Selective** compares labelled fields and requests a second reading.
3. Switch between **Cascade** and **Selective**. Both accept the same 26 exact documents. The selective policy skips seven second calls. Inspect **34** to see a date-order failure.
4. Set the cost of a mismatch to zero. Notice how the ranking changes. Download the JSON for the entire comparison, including the assumptions.

## Result on this archive

| Policy | Exact accepts | Other accepts | Review | Bad sources accepted | Calls | Recorded seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B schema only | 25 | 15 | 0 | 12 | 40 | 299.42 |
| 1.5B rules | 18 | 3 | 19 | 0 | 40 | 154.31 |
| 3B rules | 25 | 2 | 13 | 0 | 40 | 299.42 |
| 1.5B source | 18 | 0 | 22 | 0 | 40 | 154.31 |
| Cascade | 26 | 0 | 14 | 0 | 62 | 320.58 |
| **Selective** | **26** | **0** | **14** | **0** | **55** | **267.98** |
| Consensus | 17 | 0 | 23 | 0 | 80 | 453.73 |
| 3B strict | 25 | 0 | 15 | 0 | 40 | 299.42 |

The first three outcome columns partition the 40 documents. Bad sources are a subset of other accepts. There are 28 clean sources and 12 with deliberately embedded problems. Exact means a clean document with all 15 fields matching after normalization. Identifiers use the existing alphanumeric normalizer, amounts use integer cents, withholding is compared in absolute terms, names ignore case and extra spaces, and percentages are numeric. This scoring contract is local to this lab. Differences include two omitted supplier-name suffixes, so an error count cannot be read as a count of misdirected payments.

**Why the result is interesting.** A blanket second call was slower in aggregate than using 3B throughout. Selective routing made 15 second calls instead of 22, saving 52.60 recorded seconds relative to the blanket cascade in this sample. Its difference against 3B strict was 31.44 seconds, or 0.786 per document. A paired percentile bootstrap over 40 documents gives a 95% interval from −0.343 to 1.875 seconds saved per document (2,000 draws, seed 42). That interval includes zero. Timings are sums of recorded inference latencies on CPU. They exclude loading, scheduling, contention and reviewer time.

### Policy definitions and limitations

- **Schema** accepts valid 3B outputs. **Rules** adds the [original invariants](../src/doceval/validators.py). **Source** also checks eight labelled values against the original text, including dates, document and PO numbers and monetary totals.
- **3B strict**, **Cascade** and **Selective** use the same nine source checks, including the supplier name. The latter two try 1.5B first. Cascade escalates every failure. Selective stops for an invalid tax or bank identifier checksum, reversed dates, a sign violation or unsupported currency. Other failures get a second reading. An incorrect first extraction can therefore trigger unnecessary review.
- **Consensus** evaluates both models with the eight-field source guard and requires full normalized agreement. This conservative policy loses nine exact accepts compared with Selective.
- These policies were designed with knowledge of the archive. They are exploratory, with no independent holdout. The labels are only used by the scorer and the separate fault test. The router receives text and a prediction lookup. No new model inference occurs. See the [original experiment](../README.md) for recording details, [40 sources](../data/spanish_docs_synthetic.jsonl) and [160 records](../results/records.jsonl), of which only the 80 grammar-constrained responses are used here.
- The parser assumes the supplied Spanish labels. It does not validate document authenticity, scan quality, tax compliance or supplier ownership. A real release would need unseen templates, an independent supplier register, calibrated cost and review time, and business approval.

**Counterexample.** Six controlled interventions on 28 clean reference records produce 168 separate checks. The strict gate flags all 28 altered supplier names when the source stays unchanged. If both extraction and document are changed together, it flags 0 of 28. These are deterministic stress tests, excluded from the model totals. See the [machine-readable counts](measurements.json).

The cost calculator uses `holds × review price + other accepts × issue price + recorded seconds × CPU hourly rate / 3600`. It assumes perfect human review, equal severity for all mismatches and zero additional cost for an exact accept. Amounts are hypothetical.

## Architecture

```mermaid
flowchart TD
    A["Archived predictions"] --> B["Policy router"]
    T["Spanish source"] --> B
    B --> C["Rules and source checks"]
    C -->|Recoverable| D["Second reading"]
    D --> E["Final gate"]
    C -->|Accept or hold| F["Decision"]
    E --> F
    F --> G["Offline scorer"]
    L["Reference labels"] --> G
    G --> H["Bilingual dashboard"]
    F --> I["SQLite outbox"]
    I -->|Hold| R["Versioned review"]
    R -->|Approve name discrepancy| I
    I -->|Lease| J["Worker"]
    J --> K["Simulated ERP"]
    K -->|Receipt or replay| I
```

[Policy code](../src/doceval/review.py) · [SQLite ledger](../src/doceval/ledger.py) · [FastAPI routes](../src/doceval/service.py) · [Tests](../tests/test_review_lab.py)

## Run from the repository root

Use Python 3.11 or 3.12 in a clean virtual environment. The full original benchmark has separate dependencies. The review service needs only the pinned direct dependencies in this directory.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
export PYTHONPATH=src
# PowerShell instead: .venv\Scripts\Activate.ps1
# $env:PYTHONPATH = "src"
python -m pip install -r review_lab/requirements.txt
python -m doceval.review
python -m unittest discover -s tests -p test_review_lab.py
python -m doceval.build_review
python -m uvicorn doceval.service:app --host 127.0.0.1 --port 8000
```

Open [the dashboard](http://127.0.0.1:8000/) or [the API schema](http://127.0.0.1:8000/docs). The demo loads the 40 selective decisions once, using a local directory named `.invoice-lab`. To start a new isolated experiment, set `LAB_DATA` to a new directory before launch. The other seven policies remain read-only simulations.

### Container

```bash
docker build -t invoice-review -f review_lab/Dockerfile .
docker run --rm -p 127.0.0.1:8000:8000 -v invoice-review-data:/state invoice-review
```

### Deliberately lose a reply

On a fresh run, choose **Lose reply** in the local queue and dispatch the next document. A receipt exists while the local job is ready to retry. Choose **Normal** and send again. The worker recovers the first receipt. Alternatively, run this Python snippet in another terminal.

```python
import json
from urllib.request import Request, urlopen

for fault in ("lost_ack", "none"):
    req = Request("http://127.0.0.1:8000/api/dispatch",
                  data=json.dumps({"fault": fault}).encode(),
                  headers={"Content-Type": "application/json", "X-Lab-Action": "simulate"})
    with urlopen(req, timeout=5) as response:
        state = json.load(response)
    job = state["jobs"][0]
    print(job["state"], job["tries"], len(state["receipts"]))
# ready 1 1
# posted 2 1
```

For manual review, select **DOC-009**. Only an isolated supplier-name mismatch can be approved in the simulator. The action records a decision without changing the model output. An invalid document such as **DOC-029** can only be rejected. A stale version returns HTTP 409.

| Endpoint | Behavior |
| --- | --- |
| GET /api/report | Redacted comparison of the eight policies |
| GET /api/queue | Local jobs, receipt IDs and event sequence |
| POST /api/review/{key} | Supply an integer version and boolean approve |
| POST /api/dispatch | Simulate none, offline or lost_ack for the next job in ID order |
| POST /api/reconcile/{key} | Resolve an exhausted job only with a matching receipt |

**Delivery contract.** The outbox and the ERP simulator use separate SQLite databases. A write transaction claims one job. A 20-second lease and a fresh token prevent stale acknowledgements. Three failed attempts lead to manual reconciliation. The ERP simulator stores one receipt per stable source key and checks the reduced posting payload for conflicts, including tax breakdown. A new source key for the same real document could still duplicate a posting. The same key only protects the fields included in that packet. The mock idempotency guarantee requires cooperation at the receiver. The snapshot reads both stores separately and may briefly reflect different instants.

**Safety boundary.** Use only on localhost with synthetic data. No credentials, payment integration, user authentication or real ERP connector. The custom header reduces accidental browser submissions and does not authenticate users. The local log is mutable. For multi-user use, add authentication and authorization, independent review evidence, durable monitoring, backup and reconciliation procedures before connecting any transactional system.

### Verification

The [CI workflow](../.github/workflows/review-lab.yml) regenerates the HTML and measurements, checks for drift, runs 31 regression tests, builds the non-root container and exercises the HTTP service. A Chrome test runs both languages at 360, 768 and 1,366 pixels, exports JSON and checks persistence after a lost reply. Each successful run attaches screenshots and the offline dashboard. The browser check assumes a fresh **disposable** simulator after the HTTP test. Never point the smoke test at shared state.
