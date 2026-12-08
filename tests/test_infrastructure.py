"""Tests for storage atomicity, caching, rate limiting, and tracing."""

import json
import threading

import pytest

from app.config import Config
from app.observability import Trace, estimate_cost_usd
from app.rate_limit import RateLimiter
from app.services.llm import parse_json_loosely
from app.services.semantic_cache import SemanticCache
from app.services.service_manager import Location, resolve_location
from app.utils.jsonstore import JsonStore


class TestJsonStore:
    def test_round_trip(self, tmp_path):
        store = JsonStore(str(tmp_path / "d.json"), default={})
        store.write({"a": 1})
        assert store.read() == {"a": 1}

    def test_missing_file_returns_default(self, tmp_path):
        store = JsonStore(str(tmp_path / "missing.json"), default={"x": 1})
        assert store.read() == {"x": 1}

    def test_default_is_not_shared_between_reads(self, tmp_path):
        """A nested default must not be mutated through a returned copy.

        This bug let one ChunkStore's writes appear in another's reads.
        """
        store = JsonStore(str(tmp_path / "d.json"), default={"inner": {}})
        first = store.read()
        first["inner"]["leaked"] = True
        assert store.read() == {"inner": {}}

    def test_defaults_are_isolated_across_instances(self, tmp_path):
        default = {"sources": {}}
        a = JsonStore(str(tmp_path / "a.json"), default=default)
        b = JsonStore(str(tmp_path / "b.json"), default=default)

        a.update(lambda d: d["sources"].update({"x": 1}))
        assert b.read() == {"sources": {}}

    def test_corrupt_file_is_quarantined_not_overwritten(self, tmp_path):
        path = tmp_path / "d.json"
        path.write_text("{not valid json", encoding="utf-8")

        store = JsonStore(str(path), default={})
        assert store.read() == {}
        # The bad data is preserved for recovery rather than silently lost.
        assert (tmp_path / "d.json.corrupt").exists()

    def test_write_is_atomic_under_concurrency(self, tmp_path):
        """Concurrent updates must not corrupt or lose the document.

        The original wrote with a plain open()/json.dump() and could truncate
        the registry when two requests overlapped.
        """
        store = JsonStore(str(tmp_path / "d.json"), default={"count": 0})
        store.write({"count": 0})
        iterations = 40
        threads = 8

        def bump():
            for _ in range(iterations):
                store.update(lambda d: d.update({"count": d["count"] + 1}))

        workers = [threading.Thread(target=bump) for _ in range(threads)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()

        assert store.read()["count"] == threads * iterations

    def test_readers_never_see_a_torn_write(self, tmp_path):
        """An unsynchronized reader must never observe partial JSON.

        This is the actual atomicity guarantee: the file is swapped into place
        with os.replace, so a concurrent reader sees either the whole old
        document or the whole new one. On Windows the *open* can fail
        transiently during the swap (PermissionError) -- that is a locking
        artifact, not corruption, and is tolerated here. Invalid JSON is not.
        """
        path = tmp_path / "d.json"
        store = JsonStore(str(path), default={})
        store.write({"items": list(range(500))})

        torn: list[Exception] = []
        transient = 0
        reads = 0

        def reader():
            nonlocal transient, reads
            for _ in range(80):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    # Every version written has exactly 500 items; a short list
                    # would mean a partially written file.
                    assert len(data["items"]) == 500
                    reads += 1
                except PermissionError:
                    transient += 1
                except (ValueError, KeyError, AssertionError, OSError) as exc:
                    torn.append(exc)

        def writer():
            for i in range(80):
                store.write({"items": list(range(i, i + 500))})

        threads = [threading.Thread(target=reader), threading.Thread(target=writer)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not torn, f"reader observed a partial write: {torn[:3]}"
        assert reads > 0, "reader never managed a successful read"

    def test_read_retries_through_transient_lock(self, tmp_path):
        """JsonStore.read() itself must survive a concurrent writer."""
        path = tmp_path / "d.json"
        store = JsonStore(str(path), default={"items": []})
        store.write({"items": list(range(100))})

        failures: list[Exception] = []

        def reader():
            for _ in range(60):
                try:
                    data = store.read()
                    assert isinstance(data, dict)
                except Exception as exc:  # noqa: BLE001 - recording for assert
                    failures.append(exc)

        def writer():
            for i in range(60):
                store.write({"items": list(range(i, i + 100))})

        threads = [threading.Thread(target=reader), threading.Thread(target=writer)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not failures, f"JsonStore.read() raised: {failures[:3]}"
        assert not list(tmp_path.glob("*.corrupt")), (
            "a transient lock must not be mistaken for corruption"
        )

    def test_no_temp_files_left_behind(self, tmp_path):
        store = JsonStore(str(tmp_path / "d.json"), default={})
        for i in range(10):
            store.write({"i": i})
        assert not list(tmp_path.glob("*.tmp"))


class TestLocationResolution:
    def test_new_record_uses_namespace(self):
        record = {"index_name": "shared-index", "namespace": "bot-1"}
        location = resolve_location(record, "bot-1")
        assert location == Location("shared-index", "bot-1")

    def test_legacy_record_keeps_its_own_index(self):
        """Chatbots created before the namespace migration must keep working."""
        record = {"index_name": "rag-chatbot-old-12345"}
        location = resolve_location(record, "bot-1")
        assert location.index_name == "rag-chatbot-old-12345"
        assert location.namespace == ""
        assert location.is_legacy is True

    def test_shared_index_is_not_legacy(self):
        record = {"index_name": Config.PINECONE_INDEX, "namespace": "bot-1"}
        assert resolve_location(record, "bot-1").is_legacy is False

    def test_blank_namespace_falls_back_to_chatbot_id(self):
        record = {"index_name": Config.PINECONE_INDEX, "namespace": ""}
        assert resolve_location(record, "bot-9").namespace == "bot-9"


class TestSemanticCache:
    @pytest.fixture(autouse=True)
    def _enable(self, monkeypatch):
        monkeypatch.setattr(Config, "SEMANTIC_CACHE", True)
        monkeypatch.setattr(Config, "SEMANTIC_CACHE_THRESHOLD", 0.95)

    def _store(self, cache, namespace, embedding, answer="cached answer"):
        cache.store(namespace, "q", embedding, answer, [], [], "model", "provider")

    def test_near_identical_query_hits(self):
        cache = SemanticCache()
        self._store(cache, "ns", [1.0, 0.0, 0.0])
        hit = cache.lookup("ns", [0.999, 0.01, 0.0])
        assert hit is not None and hit.answer == "cached answer"

    def test_dissimilar_query_misses(self):
        cache = SemanticCache()
        self._store(cache, "ns", [1.0, 0.0, 0.0])
        assert cache.lookup("ns", [0.0, 1.0, 0.0]) is None

    def test_namespaces_are_isolated(self):
        """One chatbot must never serve another chatbot's answer."""
        cache = SemanticCache()
        self._store(cache, "bot-a", [1.0, 0.0, 0.0], answer="secret A")
        assert cache.lookup("bot-b", [1.0, 0.0, 0.0]) is None

    def test_invalidate_clears_namespace(self):
        cache = SemanticCache()
        self._store(cache, "ns", [1.0, 0.0, 0.0])
        cache.invalidate("ns")
        assert cache.lookup("ns", [1.0, 0.0, 0.0]) is None

    def test_ttl_expires_entries(self, monkeypatch):
        monkeypatch.setattr(Config, "SEMANTIC_CACHE_TTL_SECONDS", 0)
        cache = SemanticCache()
        self._store(cache, "ns", [1.0, 0.0, 0.0])
        assert cache.lookup("ns", [1.0, 0.0, 0.0]) is None

    def test_capacity_is_bounded(self, monkeypatch):
        monkeypatch.setattr(Config, "SEMANTIC_CACHE_MAX_ENTRIES", 5)
        cache = SemanticCache()
        for i in range(25):
            cache.store("ns", f"q{i}", [float(i), 1.0, 0.0], "a", [], [], "m", "p")
        assert cache.size("ns") <= 5

    def test_disabled_cache_never_hits(self, monkeypatch):
        cache = SemanticCache()
        self._store(cache, "ns", [1.0, 0.0, 0.0])
        monkeypatch.setattr(Config, "SEMANTIC_CACHE", False)
        assert cache.lookup("ns", [1.0, 0.0, 0.0]) is None

    def test_empty_embedding_is_ignored(self):
        cache = SemanticCache()
        cache.store("ns", "q", [], "a", [], [], "m", "p")
        assert cache.size("ns") == 0
        assert cache.lookup("ns", []) is None

    def test_stats_track_hit_rate(self):
        cache = SemanticCache()
        self._store(cache, "ns", [1.0, 0.0, 0.0])
        cache.lookup("ns", [1.0, 0.0, 0.0])
        cache.lookup("ns", [0.0, 1.0, 0.0])
        assert cache.stats.hits == 1
        assert cache.stats.lookups == 2
        assert cache.stats.hit_rate == pytest.approx(0.5)


class TestRateLimiter:
    def test_allows_up_to_limit(self):
        limiter = RateLimiter(3, 60)
        assert all(limiter.check("k")[0] for _ in range(3))

    def test_blocks_beyond_limit(self):
        limiter = RateLimiter(2, 60)
        limiter.check("k")
        limiter.check("k")
        allowed, retry_after = limiter.check("k")
        assert allowed is False
        assert retry_after >= 1

    def test_keys_are_independent(self):
        limiter = RateLimiter(1, 60)
        assert limiter.check("a")[0] is True
        assert limiter.check("b")[0] is True
        assert limiter.check("a")[0] is False

    def test_enforce_raises_429_with_retry_after(self):
        from fastapi import HTTPException

        limiter = RateLimiter(1, 60)
        limiter.enforce("k")
        with pytest.raises(HTTPException) as exc:
            limiter.enforce("k")
        assert exc.value.status_code == 429
        assert "Retry-After" in exc.value.headers

    def test_window_expiry_allows_again(self):
        limiter = RateLimiter(1, 0)  # Zero-length window: always expired.
        limiter.check("k")
        assert limiter.check("k")[0] is True

    def test_thread_safe(self):
        limiter = RateLimiter(100, 60)
        allowed = []

        def hit():
            for _ in range(20):
                allowed.append(limiter.check("shared")[0])

        threads = [threading.Thread(target=hit) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Exactly the limit should have been granted, no more.
        assert sum(allowed) == 100


class TestTrace:
    def test_spans_are_recorded(self):
        trace = Trace(operation="test")
        with trace.span("stage_one"):
            pass
        with trace.span("stage_two"):
            pass
        assert [s.name for s in trace.spans] == ["stage_one", "stage_two"]

    def test_span_records_error_and_reraises(self):
        trace = Trace(operation="test")
        with pytest.raises(ValueError):
            with trace.span("failing"):
                raise ValueError("boom")
        assert trace.spans[0].error is not None
        assert "boom" in trace.spans[0].error

    def test_usage_accumulates(self):
        trace = Trace(operation="test")
        trace.record_usage("gpt-4o-mini", 1000, 500)
        trace.record_usage("gpt-4o-mini", 500, 250)
        assert trace.input_tokens == 1500
        assert trace.output_tokens == 750
        assert trace.cost_usd > 0

    def test_unknown_model_costs_zero_not_crash(self):
        trace = Trace(operation="test")
        trace.record_usage("some-unreleased-model", 1000, 500)
        assert trace.cost_usd == 0.0
        assert trace.input_tokens == 1000

    def test_timings_aggregate_repeated_stages(self):
        trace = Trace(operation="test")
        for _ in range(3):
            with trace.span("repeated"):
                pass
        assert "repeated" in trace.timings()

    def test_to_dict_is_json_serializable(self):
        trace = Trace(operation="test")
        trace.set(chatbot="bot")
        with trace.span("stage", count=2):
            pass
        json.dumps(trace.to_dict())  # Must not raise.

    def test_cost_estimation(self):
        cost = estimate_cost_usd("gpt-4o-mini", 1_000_000, 0)
        assert cost == pytest.approx(0.15, rel=0.01)


class TestLooseJsonParsing:
    """LLMs wrap JSON in prose and fences often enough that strict parsing is
    a reliability bug, not a correctness win."""

    def test_plain_json(self):
        assert parse_json_loosely('{"a": 1}') == {"a": 1}

    def test_fenced_json(self):
        assert parse_json_loosely('```json\n{"a": 1}\n```') == {"a": 1}

    def test_unlabelled_fence(self):
        assert parse_json_loosely('```\n{"a": 1}\n```') == {"a": 1}

    def test_json_with_surrounding_prose(self):
        assert parse_json_loosely('Here you go: {"a": 1} -- hope that helps!') == {"a": 1}

    def test_array(self):
        assert parse_json_loosely('["one", "two"]') == ["one", "two"]

    def test_array_with_prose(self):
        assert parse_json_loosely('Alternatives: ["a", "b"]') == ["a", "b"]

    def test_unparseable_returns_none(self):
        assert parse_json_loosely("I cannot comply with that request.") is None

    def test_empty_returns_none(self):
        assert parse_json_loosely("") is None
        assert parse_json_loosely(None) is None
