"""Offline feature checks; network requests and model predictions are controlled."""
import csv
import json
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import collect_data
from build_network import build_graphs, user_metrics
from run_final_analysis import write_audit
from score_toxicity import score_answers, summarize
from stackwise import bloom
from stackwise.preprocess import split_post_body


def rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class FeatureTests(unittest.TestCase):
    def test_collector_pagination_and_backoff(self):
        pages = [
            Mock(**{"json.return_value": {"items": [1], "has_more": True, "backoff": 2}}),
            Mock(**{"json.return_value": {"items": [2, 3], "has_more": False}}),
        ]
        with patch.object(collect_data.requests, "get", side_effect=pages) as get, \
             patch.object(collect_data.time, "sleep") as sleep:
            self.assertEqual(collect_data.get_posts("/questions", limit=2, tagged="python"), [1, 2])
        self.assertEqual([c.kwargs["params"]["page"] for c in get.call_args_list], [1, 2])
        sleep.assert_called_once_with(2)

    def test_preprocessing_separates_inline_and_block_code(self):
        prose, code = split_post_body("<p>Use <code>x</code> &amp; try this.</p><pre><code>y = 2</code></pre>")
        self.assertEqual(prose, "Use & try this.")
        self.assertEqual(code, "x\n\ny = 2")

    def test_bloom_matching_order_and_ambiguity(self):
        classifier = bloom.BloomClassifier(
            [{"level": "Applying", "verbs": "apply"}, {"level": "Analyzing", "verbs": "diagnose"}],
            {"serialize": {"level": "Applying", "rationale": "Use a conversion method."}},
        )
        forms = {"applied": ("apply", {"diagnose"}), "debug": ("debug", {"diagnose"})}
        with patch.object(bloom, "verb_forms", side_effect=lambda v: forms.get(v, (v, set()))):
            for term, method in (
                ("apply", "direct"), ("applied", "lemmatized"), ("debug", "synonym"),
                ("serialize", "manual_verb"), ("frobnicate", "unmatched"),
            ):
                with self.subTest(term=term):
                    self.assertEqual(classifier.match(term)[0], method)
            with patch.object(classifier, "extract", side_effect=lambda text: iter(text.split())):
                self.assertEqual(classifier.classify("apply diagnose", "")[:3], ("", "direct", "ambiguous"))
                self.assertEqual(classifier.classify("apply debug", "")[:3], ("Applying", "direct", "classified"))

    def test_review_requires_exact_question_ids(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "labels.csv").write_text("question_id,title,clean_text,bloom_level,bloom_status\n1,Title,Body,,ambiguous\n")
            (base / "reviews.csv").write_text("question_id,level,rationale\n2,Applying,Use a method\n")
            with self.assertRaisesRegex(ValueError, "Missing IDs:.*Extra IDs:"):
                write_audit(base / "labels.csv", base / "reviews.csv", base)

    def test_network_direction_weights_layers_and_degree(self):
        questions = {
            "q1": {"asker_id": "A", "bloom_level": "Applying"},
            "q2": {"asker_id": "A", "bloom_level": "Analyzing"},
            "q3": {"asker_id": "C", "bloom_level": "Applying"},
        }
        answers = {
            "1": {"question_id": "q1", "answerer_id": "B"},
            "2": {"question_id": "q1", "answerer_id": "B"},
            "3": {"question_id": "q2", "answerer_id": "B"},
            "4": {"question_id": "q2", "answerer_id": "A"},
            "5": {"question_id": "q2", "answerer_id": ""},
            "6": {"question_id": "missing", "answerer_id": "B"},
        }
        graph, layers, asked, exclusions = build_graphs(questions, answers)
        self.assertEqual(set(graph), {"A", "B", "C"})
        self.assertEqual(dict(((u, v), w) for u, v, w in graph.edges.data("weight")), {("B", "A"): 2, ("A", "A"): 1})
        self.assertEqual(layers["Applying"]["B"]["A"]["weight"], 1)
        self.assertEqual(layers["Analyzing"]["B"]["A"]["weight"], 1)
        self.assertEqual(exclusions, {"missing_question": 1, "missing_user_id": 1})
        metrics = {m["user_id"]: m for m in user_metrics(graph, asked)}
        self.assertEqual(metrics["A"]["in_degree_centrality"], 0.5)
        self.assertEqual(metrics["A"]["out_degree_centrality"], 0)
        self.assertEqual(metrics["A"]["weighted_incoming"], 3)
        self.assertGreater(metrics["A"]["authority_score"], metrics["C"]["authority_score"])

    def test_toxicity_counts_answers_not_distinct_questions(self):
        questions = {"q": {"asker_id": "A", "bloom_level": "Applying"}}
        answers = {str(i): {"question_id": "q", "answerer_id": "B", "clean_text": body}
                   for i, body in enumerate(("First", "Second", " "), start=1)}
        predict = Mock(side_effect=[{"toxicity": 0.2}, {"toxicity": 0.8}])
        scores = score_answers(answers, predict, 1)
        edges, levels_by_pair, levels, _ = summarize(answers, questions, scores)
        expected = dict(question_count=1, answer_count=3, scored_answer_count=2, mean_toxicity=0.5)
        self.assertEqual(edges["B", "A"].metrics(), expected)
        self.assertEqual(levels_by_pair["B", "A", "Applying"].metrics(), expected)
        self.assertEqual(levels["Applying"].metrics(), expected)
        self.assertEqual(levels["Understanding"].metrics()["mean_toxicity"], "")
        self.assertEqual(answers["3"]["toxicity_status"], "empty_text")

    def test_recorded_result_tables_agree(self):
        data = ROOT / "docs" / "results"
        reviews = rows(ROOT / "data" / "bloom" / "final_question_reviews.csv")
        self.assertEqual(len({r["question_id"] for r in reviews}), 25)
        totals = defaultdict(int)
        pairs = defaultdict(int)
        for edge in rows(data / "bloom_edges.csv"):
            totals[edge["bloom_level"]] += int(edge["weight"])
            pairs[edge["answerer_id"], edge["asker_id"]] += int(edge["weight"])
        self.assertEqual((len(pairs), sum(pairs.values())), (25, 27))
        metrics = rows(data / "user_metrics.csv")
        self.assertEqual(len(metrics), 40)
        self.assertEqual(sum(int(r["weighted_outgoing"]) for r in metrics), 27)
        by_level = {r["bloom_level"]: r for r in rows(data / "bloom_toxicity.csv")}
        self.assertEqual(sum(int(r["scored_answer_count"]) for r in by_level.values()), 27)
        self.assertEqual(Counter(r["level"] for r in reviews)["Applying"], 11)
        self.assertEqual(totals["Analyzing"], 13)
        self.assertEqual(by_level["Understanding"]["mean_toxicity"], "")
        coverage = json.loads((data / "coverage.json").read_text())
        self.assertEqual(sum(coverage["verb_occurrences_by_method"].values()), 437)
