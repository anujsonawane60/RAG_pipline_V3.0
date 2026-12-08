"""Tests for the evaluation metrics and the harness's golden-set loader.

The harness is the thing that validates every other quality claim, so its own
arithmetic needs to be correct.
"""

import json

import pytest

from eval import metrics as M
from eval.run_eval import GoldenQuestion, config_snapshot, load_golden_set


class TestRecall:
    def test_perfect_recall(self):
        assert M.recall_at_k(["a", "b"], ["a", "b"], 5) == 1.0

    def test_partial_recall(self):
        assert M.recall_at_k(["a", "x"], ["a", "b"], 5) == 0.5

    def test_cutoff_is_respected(self):
        # "b" sits at position 3, outside k=2.
        assert M.recall_at_k(["x", "y", "b"], ["b"], 2) == 0.0
        assert M.recall_at_k(["x", "y", "b"], ["b"], 3) == 1.0

    def test_no_relevant_documents(self):
        assert M.recall_at_k(["a"], [], 5) == 0.0

    def test_empty_retrieval(self):
        assert M.recall_at_k([], ["a"], 5) == 0.0


class TestPrecision:
    def test_all_relevant(self):
        assert M.precision_at_k(["a", "b"], ["a", "b"], 2) == 1.0

    def test_half_noise(self):
        assert M.precision_at_k(["a", "x"], ["a"], 2) == 0.5

    def test_empty_retrieval(self):
        assert M.precision_at_k([], ["a"], 5) == 0.0


class TestHitAndMrr:
    def test_hit_found(self):
        assert M.hit_at_k(["x", "a"], ["a"], 2) == 1.0

    def test_hit_outside_k(self):
        assert M.hit_at_k(["x", "a"], ["a"], 1) == 0.0

    def test_mrr_first_position(self):
        assert M.mean_reciprocal_rank(["a", "b"], ["a"]) == 1.0

    def test_mrr_third_position(self):
        assert M.mean_reciprocal_rank(["x", "y", "a"], ["a"]) == pytest.approx(1 / 3)

    def test_mrr_no_hit(self):
        assert M.mean_reciprocal_rank(["x"], ["a"]) == 0.0

    def test_mrr_rewards_ordering_where_recall_cannot(self):
        """Moving the answer from rank 5 to rank 1 leaves recall@5 unchanged.

        This is exactly why both metrics are reported: reranking improves MRR
        long before it improves recall.
        """
        before = ["x", "y", "z", "w", "a"]
        after = ["a", "x", "y", "z", "w"]
        assert M.recall_at_k(before, ["a"], 5) == M.recall_at_k(after, ["a"], 5)
        assert M.mean_reciprocal_rank(after, ["a"]) > M.mean_reciprocal_rank(
            before, ["a"]
        )


class TestNdcg:
    def test_perfect_ordering_scores_one(self):
        assert M.ndcg_at_k(["a", "b"], ["a", "b"], 2) == pytest.approx(1.0)

    def test_worse_ordering_scores_lower(self):
        good = M.ndcg_at_k(["a", "x", "y"], ["a"], 3)
        bad = M.ndcg_at_k(["x", "y", "a"], ["a"], 3)
        assert good > bad

    def test_no_relevant(self):
        assert M.ndcg_at_k(["a"], [], 3) == 0.0

    def test_bounded_to_one(self):
        assert M.ndcg_at_k(["a", "b", "c"], ["a", "b", "c"], 3) <= 1.0


class TestContextMetrics:
    def test_context_precision(self):
        texts = ["the answer is 30 days", "irrelevant filler text"]
        assert M.context_precision(texts, ["30 days"]) == 0.5

    def test_context_precision_is_case_insensitive(self):
        assert M.context_precision(["The Answer Is 30 DAYS"], ["30 days"]) == 1.0

    def test_no_fragments(self):
        assert M.context_precision(["text"], []) == 0.0

    def test_contains_expected_partial(self):
        assert M.contains_expected("revenue was 4.2M", ["4.2", "3.8"]) == 0.5

    def test_contains_expected_all(self):
        assert M.contains_expected("4.2 and 3.8", ["4.2", "3.8"]) == 1.0


class TestGenerationMetrics:
    def test_valid_citations(self):
        citations = [{"number": 1}, {"number": 2}]
        assert M.citation_validity(citations, 3) == 1.0

    def test_invented_citation_is_penalized(self):
        """A model citing [9] against 3 sources must score below 1.0."""
        citations = [{"number": 1}, {"number": 9}]
        assert M.citation_validity(citations, 3) == 0.5

    def test_no_citations(self):
        assert M.citation_validity([], 3) == 0.0

    def test_abstention_correct_when_matching(self):
        assert M.abstained_correctly(True, True) == 1.0
        assert M.abstained_correctly(False, False) == 1.0

    def test_abstention_wrong_when_mismatched(self):
        # Answering an unanswerable question: the dangerous failure.
        assert M.abstained_correctly(False, True) == 0.0
        # Refusing an answerable one: unhelpful but safe.
        assert M.abstained_correctly(True, False) == 0.0


class TestAccumulator:
    def test_means(self):
        acc = M.MetricAccumulator()
        acc.add("recall@5", 1.0)
        acc.add("recall@5", 0.0)
        assert acc.mean("recall@5") == 0.5

    def test_none_values_are_skipped(self):
        acc = M.MetricAccumulator()
        acc.add("faithfulness", None)
        acc.add("faithfulness", 1.0)
        assert acc.count("faithfulness") == 1
        assert acc.mean("faithfulness") == 1.0

    def test_missing_metric_is_none(self):
        assert M.MetricAccumulator().mean("absent") is None

    def test_summary_rounds(self):
        acc = M.MetricAccumulator()
        acc.add("m", 1 / 3)
        assert acc.summary()["m"] == 0.3333


class TestCompare:
    def test_deltas(self):
        rows = M.compare({"recall@5": 0.61}, {"recall@5": 0.89})
        assert rows == [("recall@5", 0.61, 0.89, 0.28)]

    def test_new_metric_has_no_baseline(self):
        rows = M.compare({}, {"faithfulness": 0.9})
        assert rows == [("faithfulness", None, 0.9, None)]

    def test_metric_missing_from_current_is_dropped(self):
        assert M.compare({"old": 0.5}, {}) == []


class TestGoldenSetLoading:
    def test_loads_json_array(self, tmp_path):
        path = tmp_path / "golden.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "id": "q1",
                        "question": "What is the refund window?",
                        "relevant_sources": ["terms.pdf"],
                        "answer_fragments": ["30 days"],
                    }
                ]
            ),
            encoding="utf-8",
        )
        questions = load_golden_set(str(path))
        assert len(questions) == 1
        assert questions[0].id == "q1"
        assert questions[0].relevant_sources == ["terms.pdf"]

    def test_loads_jsonl(self, tmp_path):
        path = tmp_path / "golden.jsonl"
        path.write_text(
            '{"question": "first?"}\n{"question": "second?"}\n', encoding="utf-8"
        )
        questions = load_golden_set(str(path))
        assert [q.question for q in questions] == ["first?", "second?"]

    def test_ids_are_generated_when_absent(self, tmp_path):
        path = tmp_path / "g.json"
        path.write_text('[{"question": "no id here"}]', encoding="utf-8")
        assert load_golden_set(str(path))[0].id == "q0"

    def test_missing_question_field_is_rejected(self, tmp_path):
        path = tmp_path / "g.json"
        path.write_text('[{"expected_answer": "orphan"}]', encoding="utf-8")
        with pytest.raises(SystemExit):
            load_golden_set(str(path))

    def test_empty_file_is_rejected(self, tmp_path):
        path = tmp_path / "g.json"
        path.write_text("   ", encoding="utf-8")
        with pytest.raises(SystemExit):
            load_golden_set(str(path))

    def test_abstention_flag_parsed(self, tmp_path):
        path = tmp_path / "g.json"
        path.write_text(
            '[{"question": "out of scope?", "should_abstain": true}]', encoding="utf-8"
        )
        assert load_golden_set(str(path))[0].should_abstain is True

    def test_shipped_example_set_is_valid(self):
        """The example must stay loadable -- it is the template users copy."""
        questions = load_golden_set("eval/golden_set.example.json")
        assert len(questions) >= 5
        # A usable template demonstrates abstention cases too.
        assert any(q.should_abstain for q in questions)
        assert any(q.relevant_sources for q in questions)


class TestConfigSnapshot:
    def test_captures_quality_relevant_settings(self):
        """A saved result must record the config that produced it."""
        snapshot = config_snapshot()
        for key in (
            "hybrid_search",
            "use_rerank",
            "rerank_model",
            "child_chunk_tokens",
            "relevance_threshold",
            "contextual_retrieval",
        ):
            assert key in snapshot

    def test_snapshot_is_json_serializable(self):
        json.dumps(config_snapshot())


class TestGoldenQuestion:
    def test_defaults(self):
        q = GoldenQuestion(id="x", question="why?")
        assert q.relevant_sources == [] and q.should_abstain is False

    def test_from_dict_tolerates_missing_optionals(self):
        q = GoldenQuestion.from_dict({"question": "how?"}, 3)
        assert q.id == "q3" and q.expected_answer == ""
