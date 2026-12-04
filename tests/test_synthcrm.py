"""Regression checks for integrity, evaluation, and optional inputs."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from synthcrm.audit import validate
from synthcrm.benchmark import sample_train, split
from synthcrm.common import Config, read_json, rows_csv, rows_jsonl, write_csv, write_json, write_jsonl
from synthcrm.features import build, project
from synthcrm.metrics import completed, evaluate, rank
from synthcrm.models import score_model, replay_accessgraph
from synthcrm.sim import Organization, PlannedEvent, generate
from synthcrm.study import pack, score_study, compare_real
from synthcrm.text import NoteRenderer, allowed_notes
from synthcrm.transfer import normalized_synth, matrix


class BadRenderer:
    url = "http://127.0.0.1:8080/v1/chat/completions"
    model = "test-model"

    def complete(self, *_args, **_kwargs):
        return "Unapproved record state in this synthetic sentence.", 10


class SynthCRMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="synthcrm-tests-")
        cls.work = Path(cls.tmp.name)
        cls.cfg = Config(organizations=6, days=10, humans=6, agents=6, accounts=14,
                         events_per_actor_day=3, note_limit=6, bootstrap_samples=20)
        cls.corpus = generate(cls.cfg, cls.work / "original")
        cls.data = build(cls.corpus)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_labels_replay_and_matched_fixtures(self):
        summary = validate(self.corpus)
        self.assertTrue(summary["passed"], summary)
        self.assertEqual(summary["label_precision"], 1.0)
        self.assertEqual(summary["label_recall"], 1.0)
        self.assertEqual(summary["counts"]["label_true_positive"], 16 * self.cfg.organizations)
        by_pair = {}
        for item in self.data.incidents:
            if not item["matched"]:
                continue
            if item["pair_id"] in by_pair:
                peer = by_pair.pop(item["pair_id"])
                self.assertNotEqual(item["actor_kind"], peer["actor_kind"])
                for key in ("outcome", "action", "minute", "requested_rows", "requested_cents", "stealth"):
                    self.assertEqual(item[key], peer[key])
            else:
                by_pair[item["pair_id"]] = item
        self.assertFalse(by_pair)
        denied = [item for item in self.data.incidents if item["outcome"] == "denied"]
        self.assertTrue(denied)
        self.assertTrue(all(not completed(item) and not item["realized_cents"] for item in denied))

    def test_determinism_and_corrupt_label(self):
        repeat = generate(self.cfg, self.work / "replay")
        for path in sorted((self.corpus / "public").rglob("*")):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (repeat / path.relative_to(self.corpus)).read_bytes())
        labels = repeat / "truth" / "org000" / "event_labels.jsonl"
        content = list(rows_jsonl(labels))
        content[0]["event_id"] = "bogus"
        write_jsonl(labels, content)
        result = validate(repeat)
        self.assertFalse(result["passed"])
        self.assertEqual(result["issues"]["incorrect_or_unmatched_label"], 1)

    def test_actor_splits_and_top_k_are_comparable(self):
        partitions = split(self.data, self.cfg.seed)
        self.assertFalse(partitions["train"] & partitions["test"])
        self.assertFalse(partitions["train"] & partitions["development"])
        samples = sample_train(self.data, partitions["train"], self.cfg.seed)
        self.assertEqual(len(samples["human"]), len(samples["agent"]))
        self.assertEqual(len(samples["human"]), len(samples["mixed"]))
        self.assertTrue(all(not self.data.flags[item] for item in samples["mixed"]))
        scores, _ = score_model("ueba", self.data, samples["mixed"], self.cfg.seed)
        eligible = np.array([i for i, row in enumerate(self.data.rows) if row["org"] in partitions["test"]])
        for tickets in rank(self.data.rows, scores, eligible, 3).values():
            self.assertLessEqual(len(tickets), 3)
        summary, clusters, _ = evaluate(self.data, scores, eligible, self.data.incidents, [3])
        self.assertTrue(any(row["slice"] == "matched_agent" and row["incidents"] for row in summary))
        self.assertTrue(clusters)

    def test_weights_replay(self):
        partitions = split(self.data, self.cfg.seed)
        samples = sample_train(self.data, partitions["train"], self.cfg.seed)
        scores, parameters = score_model("accessgraph", self.data, samples["all"], self.cfg.seed)
        weights = self.work / "weights.npz"
        np.savez_compressed(weights, **parameters)
        np.testing.assert_allclose(replay_accessgraph(self.data, weights), scores, rtol=1e-5, atol=1e-6)

    def test_native_projection(self):
        records = rows_jsonl(self.corpus / "public" / "org001" / "audit.jsonl")
        row = next(e for e in records if e["action"] == "report_export" and e["entity_id"])
        native = project(row, "native")
        self.assertIsNone(native["entity_id"])
        self.assertIsNotNone(row["entity_id"])
        self.assertEqual(native["row_count"], row["row_count"])

    def test_benign_opportunity_edit_cannot_make_value_negative(self):
        org = Organization(self.cfg, 0)
        target = next(row for row in org.entities.values() if row["entity_type"] == "opportunity")
        target["amount_cents"] = 5000
        plan = PlannedEvent(1, 600, next(iter(org.actors)), "record_edit", target["entity_id"], "ui")

        class LowestAdjustment:
            def choice(self, values):
                return min(values)

        update, _, _ = org._business_update(plan, target, LowestAdjustment())
        self.assertEqual(update["amount_cents"], 0)

    def test_render_gate_and_cache(self):
        fact = {"entity_id": "org001-ca0003", "status": "closed", "language": "en"}
        cache = self.work / "cache"
        first = NoteRenderer(BadRenderer(), cache)
        note = first.render(fact, 1)
        self.assertIn(note, allowed_notes(fact))
        self.assertEqual(first.rejected, 2)
        second = NoteRenderer(BadRenderer(), cache)
        self.assertEqual(second.render(fact, 1), note)
        self.assertEqual(second.calls, 0)

    def test_study_and_aggregate_inputs(self):
        ablation = generate(replace(self.cfg, profiles=False, benign_noise=False), self.work / "ablation")
        packet = self.work / "study"
        pack(self.corpus, ablation, packet, pairs=8, seed=42)
        key = list(rows_csv(packet / "private" / "key.csv"))
        responses = self.work / "unit_test_ratings.csv"
        rows = [{"pair_id": row["pair_id"], "preferred": row["full_side"], "rater_id": f"test-{i}",
                 "rating_a": 4, "rating_b": 3}
                for i in range(2) for row in key]
        write_csv(responses, rows)
        report = score_study(packet / "private" / "key.csv", [responses], self.work / "ratings.json")
        self.assertEqual(report["responses"], 16)
        self.assertEqual(report["full_preference_rate"], 1.0)
        reference = self.work / "reference.json"
        write_json(reference, {"events_per_active_account_day": 3,
                   "action_distribution": {"login": 1}, "hour_distribution_utc": {"1": 1}})
        compare_real(self.corpus, reference, self.work / "compare.json")
        self.assertGreater(read_json(self.work / "compare.json")["action_total_variation"], 0)

    def test_transfer_matrix(self):
        other = generate(replace(self.cfg, seed=4793), self.work / "transfer-corpus")
        paths = [self.work / name for name in ("first.csv", "second.csv")]
        normalized_synth(self.corpus, paths[0])
        normalized_synth(other, paths[1])
        result = matrix(dict(zip(("one", "two"), paths)), self.work / "transfer-results", "human", 3)
        self.assertEqual(len(result), 4)
        self.assertTrue(all(row["recall_gap_vs_within"] == 0 for row in result
                            if row["train"] == row["test"] and row["recall_at_budget"] is not None))


if __name__ == "__main__":
    unittest.main()
