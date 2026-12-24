import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

from doceval.build_review import render
from doceval.ledger import Conflict, Ledger
from doceval.review import (LARGE, POLICIES, ROOT, SMALL, Prediction, canonical,
                            corpus, evidence, parse_date, report, route)


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.predictions = corpus()
        cls.report = report()
        cls.runs = cls.report["runs"]

    def test_pairs(self):
        self.assertEqual(len(self.predictions), 80)
        for doc in self.docs:
            for model in (SMALL, LARGE):
                self.assertGreater(self.predictions[doc["doc_id"], model].seconds, 0)

    def test_replay(self):
        for mode, counts in {
            "schema": (25, 15, 0, 40), "small": (18, 3, 19, 40),
            "large": (25, 2, 13, 40), "strict": (25, 0, 15, 40),
            "evidence": (18, 0, 22, 40), "cascade": (26, 0, 14, 62),
            "selective": (26, 0, 14, 55), "consensus": (17, 0, 23, 80),
        }.items():
            s = self.runs[mode]["summary"]
            self.assertEqual(tuple(s[k] for k in ("exact", "incorrect", "held", "calls")), counts)
        self.assertEqual(len(POLICIES), 8)

    def test_unsafe_inputs(self):
        for k in POLICIES:
            self.assertEqual(self.runs[k]["summary"]["traps"], 12 if k == "schema" else 0)

    def test_avoid_unused_call(self):
        def read(model):
            self.assertEqual(model, SMALL)
            return self.predictions["DOC-001", SMALL]
        self.assertTrue(route(self.docs[0]["text"], read, "selective").accepted)

    def test_not_using_larger_on_invalid_tax_id(self):
        row = self.runs["selective"]["rows"][35]
        self.assertEqual(row["calls"], 1)
        self.assertIn("invalid_spanish_tax_id_checksum", row["reasons"])

    def test_missing_record(self):
        result = route("unknown", lambda _: Prediction({}, 1.0), "selective")
        self.assertFalse(result.accepted)
        self.assertEqual(len(result.calls), 2)

    def test_swapped_reference(self):
        row = self.runs["selective"]["rows"][12]
        self.assertIn("source:doc_number", row["first"])
        self.assertTrue(row["accepted"])
        self.assertEqual(row["calls"], 2)

    def test_credit_sign(self):
        self.assertLess(canonical("total_eur", -42), 0)
        self.assertEqual(canonical("irpf_eur", -15.00), 1500)

    def test_strict_cents(self):
        for value in ("0.001", "NaN", "Infinity"):
            with self.assertRaises(ValueError):
                canonical("base_imponible", value)

    def test_three_date_formats(self):
        for val in ("2026-03-02", "02/03/2026", "2 de marzo de 2026"):
            self.assertEqual(parse_date(val), "2026-03-02")
        with self.assertRaises(ValueError):
            parse_date("31/02/2026")

    def test_ambiguous_source(self):
        doc = self.docs[0]
        errors = evidence(doc["ground_truth"], doc["text"] + "\nNúmero de documento: XYZ")
        self.assertEqual(errors, ["ambiguous:doc_number"])

    def test_no_negative_latency_savings_claim(self):
        low, _, high = self.report["seconds_saved_per_doc"]["selective"]
        self.assertLess(low, 0)
        self.assertGreater(high, 0)

    def test_shared_corruption(self):
        self.assertEqual(sum(r["n"] for r in self.report["stress"].values()), 168)
        self.assertEqual(self.report["stress"]["both_changed"]["strict_held"], 0)

    def test_bad_strategy(self):
        with self.assertRaises(ValueError):
            route("", None, "always")

    def test_no_identifier_values_in_report(self):
        serialized = json.dumps(self.report)
        for doc in self.docs:
            self.assertNotIn(doc["ground_truth"]["supplier_tax_id"], serialized)
            if doc["ground_truth"]["iban"]:
                self.assertNotIn(doc["ground_truth"]["iban"], serialized)

    def test_dashboard_is_current(self):
        for file, text in render().items():
            self.assertEqual((ROOT / "review_lab" / file).read_text(encoding="utf-8"), text)


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = tmp.name
        self.now = 0
        self.lab = Ledger(self.path, lambda: self.now)
        self.lab.import_archive()

    def test_restart(self):
        self.lab.dispatch()
        other = Ledger(self.path)
        self.assertEqual(other.import_archive(), 0)
        self.assertEqual(other.snapshot()["receipts"], ["DOC-001"])

    def test_duplicate_after_lost_reply(self):
        for fault in ("lost_ack", "none"):
            self.assertEqual(self.lab.dispatch(fault), "DOC-001")
        state = self.lab.snapshot()
        self.assertEqual(state["receipts"], ["DOC-001"])
        self.assertEqual(state["jobs"][0]["tries"], 2)

    def test_expired_worker(self):
        key, payload, old = self.lab.claim()
        ref = self.lab.send(key, payload)
        self.now = 21
        self.lab.dispatch()
        with self.assertRaises(Conflict):
            self.lab.finish(key, old, ref)
        self.assertEqual(self.lab.snapshot()["receipts"], [key])

    def test_retry_limit(self):
        for _ in range(3):
            self.lab.dispatch("lost_ack")
        self.assertEqual(self.lab.snapshot()["jobs"][0]["state"], "dead")
        self.lab.reconcile("DOC-001")
        self.assertEqual(self.lab.snapshot()["jobs"][0]["state"], "posted")

    def test_cannot_invent_receipt(self):
        for _ in range(3):
            self.lab.dispatch("offline")
        with self.assertRaises(Conflict):
            self.lab.reconcile("DOC-001")
        self.assertFalse(self.lab.snapshot()["receipts"])

    def test_lease_exhaustion(self):
        for _ in range(3):
            self.assertEqual(self.lab.claim()[0], "DOC-001")
            self.now += 21
        self.assertEqual(self.lab.claim()[0], "DOC-002")
        self.assertEqual(self.lab.snapshot()["jobs"][0]["state"], "dead")

    def test_invalid_claim_duration(self):
        with self.assertRaises(ValueError):
            self.lab.claim(0)

    def test_concurrent_dispatch(self):
        with ThreadPoolExecutor(max_workers=6) as pool:
            sent = list(pool.map(lambda _: self.lab.dispatch(), range(45)))
        self.assertEqual(len(set(sent) - {None}), 26)
        self.assertEqual(sent.count(None), 19)
        self.assertEqual(len(self.lab.snapshot()["receipts"]), 26)

    def test_parallel_reviews(self):
        def approve(_):
            try:
                self.lab.review("DOC-009", 1, True)
                return True
            except Conflict:
                return False
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(sum(pool.map(approve, range(4))), 1)

    def test_no_override_of_blocked(self):
        with self.assertRaises(Conflict):
            self.lab.review("DOC-029", 1, True)
        self.lab.review("DOC-029", 1, False)
        self.assertEqual(self.lab.snapshot()["jobs"][28]["state"], "rejected")

    def test_rollback_whole_batch(self):
        with self.assertRaises(Conflict):
            self.lab.enqueue([("EXTRA", {}, []), ("DOC-001", {"total_eur": 43}, [])])
        self.assertEqual(len(self.lab.snapshot()["jobs"]), 40)

    def test_conflicting_tax_split(self):
        self.lab.enqueue([("K", {"base": 100, "tax": 10, "total": 110}, [])])
        with self.assertRaises(Conflict):
            self.lab.enqueue([("K", {"base": 90, "tax": 20, "total": 110}, [])])

    def test_bad_sink_payload(self):
        self.lab.send("X", "first")
        with self.assertRaises(Conflict):
            self.lab.send("X", "second")

    def test_log_tracks_versions(self):
        self.lab.dispatch("offline")
        self.lab.dispatch()
        events = [e for e in self.lab.snapshot()["events"] if e["id"] == "DOC-001"]
        self.assertEqual([e["version"] for e in events], [1, 2, 3, 4, 5])

    def test_no_fault_injection_from_arbitrary_value(self):
        with self.assertRaises(ValueError):
            self.lab.dispatch("invalid")
