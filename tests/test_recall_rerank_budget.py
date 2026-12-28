"""Rerank normalization (opt-in sigmoid) + read-side network budget (A1/A2/A5).

- sigmoid: only when ``rerank_sigmoid_enabled`` is on; optional, off by
  default. When off the backend's 0~1 ``relevance_score`` passes through
  untouched; when on, scores go through sigmoid and the sentinel becomes 0.0.
- sentinel: candidates rerank did not return get -1.0 (off) / 0.0 (on) and
  queue at the tail; with a threshold > 0 the off-mode sentinel row is
  filtered out (documented, not "never silently dropped").
- empty result: treated as a failure -> existing fail-open (plain vector
  order, score_is_absolute=False, complete candidate pool), in both modes.
- rerank validation: NaN/inf/out-of-range/duplicate index -> fail open.
- network budget: hard timeout on embed/rerank, consecutive-timeout
  cooldown, in-window calls skipped; plain 500 does not cool down; the
  cooldown state machine resets on every non-timeout exit; a cooldown of 0
  disables it; cooldown skips do not query the DB and never set
  score_is_absolute; the write path keeps embedding during a read cooldown.
- embed_query: unreachable upstream re-raises; other failures return None;
  embed_one keeps the write-side fail-open contract.

Run (plugin dir): python tests/test_recall_rerank_budget.py
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import math
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import httpx  # noqa: E402
from _harness import load_module  # noqa: E402

_circuit_breaker = load_module("circuit_breaker")
_clients = load_module("clients")
_config = load_module("config")
_kernel = load_module("memory_kernel")
_vector_ops = load_module("vector_ops")

MemoryDBCircuitBreaker = _circuit_breaker.MemoryDBCircuitBreaker
LocalMemoryConfig = _config.LocalMemoryConfig
LocalMemoryKernel = _kernel.LocalMemoryKernel
EmbeddingService = _vector_ops.EmbeddingService
KiraEmbeddingClient = _clients.KiraEmbeddingClient
_sigmoid = _kernel._sigmoid

_NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
_ROW_SEQ = iter(range(1, 100000))


# ----------------------------------------------------------------------
# log capture (all plugin modules share the "stub" logger under _harness)
# ----------------------------------------------------------------------


@contextmanager
def _capture_logs():
    logger = logging.getLogger("stub")
    records: list[logging.LogRecord] = []

    class _Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _Handler(level=logging.DEBUG)
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


def _warnings(records) -> list[str]:
    return [r.getMessage() for r in records if r.levelno == logging.WARNING]


def _debugs(records) -> list[str]:
    return [r.getMessage() for r in records if r.levelno == logging.DEBUG]


def _count(msgs: list[str], needle: str) -> int:
    return sum(1 for m in msgs if needle in m)


# ----------------------------------------------------------------------
# stubs
# ----------------------------------------------------------------------


class _FakeBreaker(MemoryDBCircuitBreaker):
    async def is_available(self) -> bool:  # noqa: D102
        return True

    async def peek_available(self) -> bool:  # noqa: D102
        return True

    async def record_failure(self) -> None:  # noqa: D102
        pass

    async def record_success(self) -> None:  # noqa: D102
        pass


class _StubEmbedding:
    """embed_one always returns a vector (no embed_query -> the kernel's
    getattr falls back to embed_one)."""

    def __init__(self) -> None:
        self.calls = 0

    async def embed_one(self, text):
        self.calls += 1
        return [0.1]


class _AlwaysSlowEmbed:
    """embed_query sleeps past the read-side hard timeout; counts calls."""

    def __init__(self, delay: float = 5.0) -> None:
        self.delay = delay
        self.calls = 0

    async def embed_query(self, text):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return [0.1]

    async def embed_one(self, text):
        self.calls += 1
        return [0.1]


class _FlakyEmbed:
    """Per-call script: "slow" sleeps past the timeout, "ok" returns a vector."""

    def __init__(self, modes) -> None:
        self.modes = list(modes)
        self.calls = 0

    async def embed_query(self, text):
        mode = self.modes[self.calls]
        self.calls += 1
        if mode == "slow":
            await asyncio.sleep(5.0)
        return [0.1]

    async def embed_one(self, text):
        self.calls += 1
        return [0.1]


class _ErrorEmbed:
    """embed_query raises the injected exception."""

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.calls = 0

    async def embed_query(self, text):
        self.calls += 1
        raise self.exc

    async def embed_one(self, text):
        self.calls += 1
        return [0.1]


class _SlowRerank:
    """rerank sleeps past the read-side hard timeout; counts calls."""

    def __init__(self, delay: float = 5.0) -> None:
        self.delay = delay
        self.calls = 0

    async def rerank(self, query, documents, top_k: int = 10):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return [(i, 1.0) for i in range(len(documents))]


class _FlakyRerank:
    """Per-call script: sleep, raise a client error, or return a canned result."""

    def __init__(self, modes) -> None:
        self.modes = list(modes)
        self.calls = 0

    async def rerank(self, query, documents, top_k: int = 10):
        mode = self.modes[self.calls]
        self.calls += 1
        if mode == "slow":
            await asyncio.sleep(5.0)
        if isinstance(mode, Exception):
            raise mode
        return mode


class _ListRerank:
    """rerank returns canned (index, score) pairs; counts calls."""

    def __init__(self, result) -> None:
        self.result = result
        self.calls = 0

    async def rerank(self, query, documents, top_k: int = 10):
        self.calls += 1
        return self.result


class _HttpErrorRerank:
    """rerank raises an HTTPStatusError with the given status code."""

    def __init__(self, status: int) -> None:
        self.status = status
        self.calls = 0

    async def rerank(self, query, documents, top_k: int = 10):
        self.calls += 1
        request = httpx.Request("POST", "https://example.invalid/rerank")
        response = httpx.Response(self.status, request=request)
        raise httpx.HTTPStatusError(
            f"status {self.status}", request=request, response=response
        )


class _RecallDB:
    """Stub DB for the recall consumer side (plus write-path ingest)."""

    def __init__(self, rows) -> None:
        self.rows = rows
        self.search_calls = 0
        self.expansion_calls = 0
        self.insert_calls = 0

    async def search_chat_summaries(self, **kwargs):
        self.search_calls += 1
        return list(self.rows)

    async def fetch_recent_session_participants(self, **kwargs):
        self.expansion_calls += 1
        return []

    async def reinforce_summaries(self, doc_ids) -> None:
        return None

    async def insert_chat_summary(self, **kwargs) -> None:
        self.insert_calls += 1
        return None


def _row(doc_id: str, relevance: float, occurred_at=None, rrf=None) -> dict:
    row = {
        "id": next(_ROW_SEQ),
        "document_id": doc_id,
        "kind": "chat_summary",
        "session_id": "s1",
        "user_id": "123",
        "content": f"内容-{doc_id}",
        "occurred_at": occurred_at or _NOW,
        "relevance": relevance,
        "embedding": None,
    }
    if rrf is not None:
        row["rrf"] = rrf
    return row


def _kernel(
    db, *, embedding=None, rerank=None, kernel_cls=LocalMemoryKernel, **cfg_over
) -> LocalMemoryKernel:
    cfg_over.setdefault("recall_time_label_mode", "relative")
    config = LocalMemoryConfig(dsn="postgresql://stub", **cfg_over)
    kernel = kernel_cls(
        db=db,
        embedding_service=embedding or _StubEmbedding(),
        circuit_breaker=_FakeBreaker(failure_threshold=5, recovery_seconds=1.0),
        config=config,
        bot_id="bot001",
        rerank_client=rerank,
    )
    kernel._now = staticmethod(lambda: _NOW)
    return kernel


# ----------------------------------------------------------------------
# sigmoid (opt-in)
# ----------------------------------------------------------------------


def test_sigmoid_values_and_monotonic() -> None:
    assert _sigmoid(0.0) == 0.5
    assert _sigmoid(2.0) == 1.0 / (1.0 + math.exp(-2.0))
    assert _sigmoid(-2.0) == math.exp(-2.0) / (1.0 + math.exp(-2.0))
    assert _sigmoid(2.0) > 0.5 > _sigmoid(-2.0)
    for x in (-1e6, -745.0, -11.0, 11.0, 745.0, 1e6):
        p = _sigmoid(x)
        assert math.isfinite(p)
        assert 0.0 <= p <= 1.0
    grid = [-50, -11, -2, -0.5, 0, 0.5, 2, 11, 50]
    scores = [_sigmoid(x) for x in grid]
    assert scores == sorted(scores)
    assert len(set(scores)) == len(scores)


async def test_invoke_rerank_sigmoid_mode() -> None:
    rerank = _ListRerank([(0, -2.0), (1, 0.0), (2, 2.0)])
    kernel = _kernel(_RecallDB([]), rerank=rerank, rerank_sigmoid_enabled=True)

    scores = dict(await kernel._invoke_rerank("Q", ["a", "b", "c"]))
    assert scores[0] == _sigmoid(-2.0)
    assert scores[1] == 0.5
    assert scores[2] == _sigmoid(2.0)


async def test_invoke_rerank_passthrough_mode() -> None:
    rerank = _ListRerank([(0, 0.1), (1, 0.9)])
    kernel = _kernel(_RecallDB([]), rerank=rerank)  # default off
    scores = dict(await kernel._invoke_rerank("Q", ["a", "b"]))
    assert scores == {0: 0.1, 1: 0.9}


async def test_rerank_sigmoid_mode_is_snapshotted_before_request() -> None:
    for initial_mode in (False, True):
        started = asyncio.Event()
        release = asyncio.Event()

        class GatedRerank(_ListRerank):
            async def rerank(
                self, query, documents, top_k=10, *, started=started, release=release
            ):
                started.set()
                await release.wait()
                return await super().rerank(query, documents, top_k)

        db = _RecallDB([_row("A", 0.9), _row("B", 0.8)])
        kernel = _kernel(
            db, rerank=GatedRerank([(0, 0.5)]), rerank_sigmoid_enabled=initial_mode
        )
        search = asyncio.create_task(kernel.search(query="Q", top_k=2, session_id="s1"))
        try:
            await asyncio.wait_for(started.wait(), 2)
            kernel.config.rerank_sigmoid_enabled = not initial_mode
        finally:
            release.set()
            first = await search

        expected = {False: [0.5, -1.0], True: [_sigmoid(0.5), 0.0]}
        assert [item.score for item in first] == expected[initial_mode]
        second = await kernel.search(query="Q", top_k=2, session_id="s1")
        assert [item.score for item in second] == expected[not initial_mode]


async def test_rerank_real_zero_wins_tie_with_missing_score() -> None:
    db = _RecallDB([_row("missing", 0.9), _row("first", 0.8), _row("second", 0.7)])
    kernel = _kernel(
        db,
        rerank=_ListRerank([(2, -1000.0), (1, -1000.0)]),
        rerank_sigmoid_enabled=True,
        recall_relevance_threshold=0.0,
    )
    items = await kernel.search(query="Q", top_k=1, session_id="s1")
    assert [(item.content, item.score) for item in items] == [("内容-first", 0.0)]


# ----------------------------------------------------------------------
# _invoke_rerank validation (finite / index range / duplicate)
# ----------------------------------------------------------------------


async def _invoke_raises(result) -> None:
    kernel = _kernel(_RecallDB([]), rerank=_ListRerank(result))
    try:
        await kernel._invoke_rerank("Q", ["a", "b"])
    except ValueError:
        return
    raise AssertionError(f"expected ValueError for {result!r}")


async def test_invoke_rerank_rejects_non_finite_scores() -> None:
    await _invoke_raises([(0, float("nan"))])
    await _invoke_raises([(0, float("inf"))])
    await _invoke_raises([(0, float("-inf"))])


async def test_invoke_rerank_rejects_bad_index() -> None:
    await _invoke_raises([(5, 1.0)])  # out of range (2 documents)
    await _invoke_raises([(-1, 1.0)])  # negative
    await _invoke_raises([(0, 1.0), (0, 2.0)])  # duplicate
    await _invoke_raises([(0.5, 1.0)])  # non-integer


async def test_invoke_rerank_bad_result_fails_open_in_search() -> None:
    db = _RecallDB([_row("A", 0.8), _row("B", 0.95)])
    kernel = _kernel(db, rerank=_ListRerank([(0, float("nan"))]))
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    # Degraded to plain vector order, pool complete, cosine scale
    assert [i.content for i in items] == ["内容-B", "内容-A"]
    assert items[0].score == 0.95


# ----------------------------------------------------------------------
# two sigmoid modes through search: passthrough / sigmoid / sentinel / empty
# ----------------------------------------------------------------------


async def test_modes_passthrough_and_sentinel_off() -> None:
    db = _RecallDB([_row("A", 0.1), _row("B", 0.2)])
    rerank = _ListRerank([(0, 0.9)])  # only A returned
    kernel = _kernel(db, rerank=rerank)  # sigmoid off
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert [i.content for i in items] == ["内容-A", "内容-B"]
    assert items[0].score == 0.9  # passthrough, not sigmoid
    assert items[1].score == -1.0  # off-mode sentinel


async def test_modes_sigmoid_and_sentinel_on() -> None:
    db = _RecallDB([_row("A", 0.1), _row("B", 0.2)])
    rerank = _ListRerank([(0, 0.9)])
    kernel = _kernel(db, rerank=rerank, rerank_sigmoid_enabled=True)
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert [i.content for i in items] == ["内容-A", "内容-B"]
    assert math.isclose(items[0].score, _sigmoid(0.9))
    assert items[1].score == 0.0  # on-mode sentinel


async def test_empty_result_fails_open_both_modes() -> None:
    for sigmoid_on in (False, True):
        db = _RecallDB([_row("A", 0.8), _row("B", 0.95)])
        kernel = _kernel(db, rerank=_ListRerank([]), rerank_sigmoid_enabled=sigmoid_on)
        items = await kernel.search(query="Q", top_k=5, session_id="s1")
        assert [i.content for i in items] == ["内容-B", "内容-A"]
        assert items[0].score == 0.95  # cosine, not sentinel/sigmoid


async def test_partial_result_threshold_filters_off_sentinel() -> None:
    # Off mode: sentinel -1.0 is below any positive threshold -> the
    # unreturned candidate is filtered by the threshold (documented, not a
    # silent-drop contradiction).
    db = _RecallDB([_row("A", 0.9), _row("B", 0.8), _row("C", 0.7)])
    rerank = _ListRerank([(2, 0.9), (0, 0.8)])  # B unreturned -> -1.0
    kernel = _kernel(db, rerank=rerank, recall_relevance_threshold=0.1)
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert [i.content for i in items] == ["内容-C", "内容-A"]


def test_default_threshold_and_new_keys() -> None:
    cfg = LocalMemoryConfig(dsn="postgresql://stub")
    assert cfg.recall_relevance_threshold == 0.0
    assert cfg.rerank_sigmoid_enabled is False
    assert cfg.recall_embed_timeout_ms == 2000
    assert cfg.recall_rerank_timeout_ms == 3000
    assert cfg.recall_network_cooldown_seconds == 60.0


def test_schema_json_matches_model_fields() -> None:
    plugin_dir = Path(__file__).resolve().parent.parent
    schema = json.loads((plugin_dir / "schema.json").read_text(encoding="utf-8"))
    # The KiraAI host injects these four keys outside LocalMemoryConfig.
    host_keys = {"enabled", "allowed_sessions", "allowed_users", "enabled_tools"}
    fields = set(LocalMemoryConfig.model_fields)
    assert fields <= set(schema)
    assert set(schema) == fields | host_keys
    assert schema["rerank_sigmoid_enabled"]["default"] is False


# ----------------------------------------------------------------------
# threshold interacts with sigmoid / rrf
# ----------------------------------------------------------------------


async def test_threshold_applies_to_passthrough_score() -> None:
    db = _RecallDB([_row("low", 0.99), _row("high", 0.10)])
    rerank = _ListRerank([(1, 0.8), (0, 0.2)])  # passthrough 0~1
    kernel = _kernel(db, rerank=rerank, recall_relevance_threshold=0.5)
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert [i.content for i in items] == ["内容-high"]


async def test_rerank_success_overrides_rrf_threshold() -> None:
    # Hybrid rows carry RRF; on a successful rerank, score_is_absolute=True and
    # the threshold must apply to the rerank scores, not the RRF fused score.
    db = _RecallDB(
        [
            _row("A", 0.1, rrf=0.9),
            _row("B", 0.1, rrf=0.8),
        ]
    )
    rerank = _ListRerank([(0, 0.6), (1, 0.2)])
    kernel = _kernel(db, rerank=rerank, recall_relevance_threshold=0.5)
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert [i.content for i in items] == ["内容-A"]  # B's 0.2 rerank dropped


# ----------------------------------------------------------------------
# sentinel + time decay
# ----------------------------------------------------------------------


async def test_sentinel_not_boosted_by_decay_off() -> None:
    old = datetime(2000, 1, 1, tzinfo=timezone.utc)
    db = _RecallDB([_row("A", 0.1), _row("B", 0.9, occurred_at=old)])
    rerank = _ListRerank([(0, 0.5)])  # only A returned; B -> -1.0 sentinel
    kernel = _kernel(
        db,
        rerank=rerank,
        recall_time_decay_enabled=True,
        recall_time_decay_half_life_days=1.0,
    )
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert [i.content for i in items] == ["内容-A", "内容-B"]
    assert items[-1].score <= 0.0


async def test_sentinel_not_boosted_by_decay_on() -> None:
    old = datetime(2000, 1, 1, tzinfo=timezone.utc)
    db = _RecallDB([_row("A", 0.1), _row("B", 0.9, occurred_at=old)])
    rerank = _ListRerank([(0, 0.5)])
    kernel = _kernel(
        db,
        rerank=rerank,
        rerank_sigmoid_enabled=True,
        recall_time_decay_enabled=True,
        recall_time_decay_half_life_days=1.0,
    )
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert [i.content for i in items] == ["内容-A", "内容-B"]
    assert items[-1].score == 0.0  # sentinel stays 0.0


# ----------------------------------------------------------------------
# embed cooldown state machine: success reset / window expiry / non-network
# ----------------------------------------------------------------------


async def test_embed_timeout_success_timeout_no_cooldown() -> None:
    emb = _FlakyEmbed(["slow", "ok", "slow"])
    kernel = _kernel(
        _RecallDB([_row("A", 0.9)]),
        embedding=emb,
        recall_embed_timeout_ms=100,
        recall_network_cooldown_seconds=60.0,
    )
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    await kernel.search(query="Q", top_k=5, session_id="s1")  # success resets
    assert kernel._embed_timeout_streak == 0
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    # The success reset the streak, so the third (timeout) is not consecutive
    assert kernel._embed_down_until == 0.0
    assert emb.calls == 3


async def test_embed_streak_follows_completion_despite_blocked_expansion() -> None:
    async def exercise(*, first_times_out: bool) -> None:
        release_expansion = asyncio.Event()
        first_streak_updated = asyncio.Event()
        watch_streak = False

        class ObservedKernel(LocalMemoryKernel):
            def __setattr__(self, name, value):
                super().__setattr__(name, value)
                if watch_streak and name == "_embed_timeout_streak":
                    first_streak_updated.set()

        class ScriptedEmbedding(_StubEmbedding):
            async def embed_one(self, text):
                self.calls += 1
                if text != ("B" if first_times_out else "A"):
                    raise asyncio.TimeoutError
                return [0.1]

        emb = ScriptedEmbedding()
        kernel = _kernel(
            _RecallDB([_row("A", 0.9)]), embedding=emb, kernel_cls=ObservedKernel
        )

        async def expand(scope, session_id, platform):
            if session_id == "A":
                # Observe A's streak update while its search is blocked here.
                await release_expansion.wait()
            return [], []

        kernel._derive_expanded_users = expand

        async def search(session_id):
            return await kernel.search(query=session_id, top_k=1, session_id=session_id)

        watch_streak = True
        delayed = asyncio.create_task(search("A"))
        try:
            await asyncio.wait_for(first_streak_updated.wait(), 2)
            watch_streak = False
            assert not delayed.done()
            assert kernel._embed_timeout_streak == int(first_times_out)
            assert bool(await search("B")) is first_times_out
            if first_times_out:
                assert await search("C") == []
        finally:
            release_expansion.set()
            delayed_items = await delayed
        assert bool(delayed_items) is not first_times_out
        assert kernel._embed_down_until == 0.0
        assert kernel._embed_timeout_streak == 1

        # Either sequence ended with one genuine timeout. The next timeout
        # must trip the window, and the following search must not call embed.
        assert await search("D") == []
        assert kernel._embed_down_until > 0.0
        assert kernel._embed_timeout_streak == 0
        calls = emb.calls
        assert await search("E") == []
        assert emb.calls == calls

    # Timeout, success, timeout; then success, timeout with success read late.
    for first_times_out in (True, False):
        await exercise(first_times_out=first_times_out)


async def test_rerank_timeout_success_timeout_no_cooldown() -> None:
    rerank = _FlakyRerank(["slow", [(0, 1.0), (1, 0.9)], "slow"])
    kernel = _kernel(
        _RecallDB([_row("A", 0.9), _row("B", 0.8)]),
        rerank=rerank,
        recall_rerank_timeout_ms=100,
        recall_network_cooldown_seconds=60.0,
    )
    await kernel.search(query="Q", top_k=5, session_id="s1")
    await kernel.search(query="Q", top_k=5, session_id="s1")  # success resets
    assert kernel._rerank_timeout_streak == 0
    await kernel.search(query="Q", top_k=5, session_id="s1")
    assert kernel._rerank_down_until == 0.0
    assert rerank.calls == 3


async def test_embed_non_network_error_does_not_cool() -> None:
    emb = _ErrorEmbed(ValueError("bad query"))
    kernel = _kernel(
        _RecallDB([_row("A", 0.9)]),
        embedding=emb,
        recall_network_cooldown_seconds=60.0,
    )
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    assert kernel._embed_down_until == 0.0
    assert kernel._embed_timeout_streak == 0
    await kernel.search(query="Q", top_k=5, session_id="s1")
    assert emb.calls == 2  # not cooled: retried


async def test_embed_window_expires_and_rewarns() -> None:
    emb = _AlwaysSlowEmbed()
    kernel = _kernel(
        _RecallDB([_row("A", 0.9)]),
        embedding=emb,
        recall_embed_timeout_ms=100,
        recall_network_cooldown_seconds=60.0,
    )
    with _capture_logs() as rec:
        await kernel.search(query="Q", top_k=5, session_id="s1")  # t1
        await kernel.search(query="Q", top_k=5, session_id="s1")  # t2 -> cooldown
        assert kernel._embed_down_until > 0.0
        await kernel.search(query="Q", top_k=5, session_id="s1")  # warn once
        await kernel.search(query="Q", top_k=5, session_id="s1")  # debug
        assert emb.calls == 2
        assert _count(_warnings(rec), "嵌入上游冷却中") == 1
        assert _count(_debugs(rec), "embedding 冷却中") == 1

        # Expire the window manually: the next round retries ...
        kernel._embed_down_until = time.monotonic() - 1.0
        await kernel.search(query="Q", top_k=5, session_id="s1")
        assert emb.calls == 3
        # Window expiry resets the once-per-window warning flag
        assert kernel._embed_cooldown_warned is False
        await kernel.search(query="Q", top_k=5, session_id="s1")  # trip again
        await kernel.search(query="Q", top_k=5, session_id="s1")  # warn again
        assert _count(_warnings(rec), "嵌入上游冷却中") == 2


async def test_rerank_window_expiry_retries() -> None:
    rerank = _SlowRerank()
    kernel = _kernel(
        _RecallDB([_row("A", 0.9), _row("B", 0.8)]),
        rerank=rerank,
        recall_rerank_timeout_ms=100,
        recall_network_cooldown_seconds=60.0,
    )
    await kernel.search(query="Q", top_k=5, session_id="s1")  # t1
    await kernel.search(query="Q", top_k=5, session_id="s1")  # trip
    assert kernel._rerank_down_until > 0.0
    await kernel.search(query="Q", top_k=5, session_id="s1")  # skipped
    assert rerank.calls == 2
    assert kernel._rerank_cooldown_warned is True
    kernel._rerank_down_until = time.monotonic() - 1.0  # expire
    await kernel.search(query="Q", top_k=5, session_id="s1")
    assert rerank.calls == 3  # retried after expiry
    assert kernel._rerank_cooldown_warned is False  # expiry reset the flag


async def test_cooldown_keeps_candidates_for_dedup() -> None:
    # With reranking unavailable, the tail must still fill the quota after dedup.
    rows = [_row(str(i), 1.0 - i * 0.01) for i in range(12)]
    for row in rows[:10]:
        row["embedding"] = [1.0, 0.0, 0.0]
    rows[10]["embedding"] = [0.0, 1.0, 0.0]
    rows[11]["embedding"] = [0.0, 0.0, 1.0]
    rerank = _ListRerank([])
    kernel = _kernel(
        _RecallDB(rows),
        rerank=rerank,
        rerank_candidates=4,
        dedup_similarity_threshold=0.95,
        recall_relevance_threshold=0.0,
    )
    kernel._rerank_down_until = time.monotonic() + 60.0
    items = await kernel.search(query="Q", top_k=3, session_id="s1")
    assert [item.id for item in items] == ["0", "10", "11"]
    assert rerank.calls == 0


async def test_cooldown_skip_does_not_set_absolute_score() -> None:
    # Hybrid rows carry rrf; while rerank is cooling, score_is_absolute must
    # stay False so the RRF-scale threshold is skipped. If the skip branch
    # wrongly set it True, the 0.5 threshold would drop every row.
    kernel = _kernel(
        _RecallDB([_row("A", 0.1, rrf=0.03), _row("B", 0.1, rrf=0.02)]),
        rerank=_ListRerank([(0, 1.0)]),
        recall_relevance_threshold=0.5,
    )
    kernel._rerank_down_until = time.monotonic() + 60.0
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert [i.content for i in items] == ["内容-A", "内容-B"]


async def test_zero_cooldown_never_disables_or_warns_cooling() -> None:
    emb = _AlwaysSlowEmbed()
    kernel = _kernel(
        _RecallDB([_row("A", 0.9)]),
        embedding=emb,
        recall_embed_timeout_ms=100,
        recall_network_cooldown_seconds=0.0,
    )
    with _capture_logs() as rec:
        for _ in range(4):
            assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
        assert emb.calls == 4  # never skipped
        assert kernel._embed_down_until == 0.0
        assert _count(_warnings(rec), "冷却") == 0


def _assert_cooldown_cleared(kernel) -> None:
    assert kernel._embed_down_until == kernel._rerank_down_until == 0.0
    assert kernel._embed_timeout_streak == kernel._rerank_timeout_streak == 0
    assert not kernel._embed_cooldown_warned and not kernel._rerank_cooldown_warned


async def test_hot_disable_clears_existing_cooldowns() -> None:
    emb = _StubEmbedding()
    rerank = _ListRerank([(0, 0.8)])
    kernel = _kernel(_RecallDB([_row("A", 0.5)]), embedding=emb, rerank=rerank)
    kernel._rerank_down_until = time.monotonic() + 60.0
    assert (await kernel.search(query="Q", top_k=5, session_id="s1"))[0].score == 0.5
    assert rerank.calls == 0 and kernel._rerank_cooldown_warned

    kernel._embed_down_until = time.monotonic() + 60.0
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    assert emb.calls == 1 and kernel._embed_cooldown_warned
    kernel._embed_timeout_streak = kernel._rerank_timeout_streak = 1

    kernel.config.recall_network_cooldown_seconds = 0
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert items[0].score == 0.8
    assert (emb.calls, rerank.calls) == (2, 1)
    _assert_cooldown_cleared(kernel)


async def test_hot_disable_during_embedding_retries_rerank() -> None:
    embed_started = asyncio.Event()
    release_embed = asyncio.Event()

    class GatedEmbedding(_StubEmbedding):
        async def embed_one(self, text):
            embed_started.set()
            await release_embed.wait()
            return await super().embed_one(text)

    rerank = _ListRerank([(0, 0.8)])
    kernel = _kernel(
        _RecallDB([_row("A", 0.5)]),
        embedding=GatedEmbedding(),
        rerank=rerank,
    )
    kernel._rerank_down_until = time.monotonic() + 60.0
    kernel._rerank_timeout_streak = 1
    kernel._rerank_cooldown_warned = True
    search = asyncio.create_task(kernel.search(query="Q", top_k=5, session_id="s1"))
    try:
        await asyncio.wait_for(embed_started.wait(), 2)
        kernel.config.recall_network_cooldown_seconds = 0
    finally:
        release_embed.set()
        items = await search
    assert items[0].score == 0.8 and rerank.calls == 1
    _assert_cooldown_cleared(kernel)


class _CaptureRecallLog:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def write(self, event: dict) -> None:
        self.events.append(event)


async def test_early_exit_logs_skipped_reason() -> None:
    emb = _AlwaysSlowEmbed()
    kernel = _kernel(
        _RecallDB([_row("A", 0.9)]),
        embedding=emb,
        recall_embed_timeout_ms=100,
        recall_network_cooldown_seconds=60.0,
    )
    log = _CaptureRecallLog()
    kernel._recall_log = log
    await kernel.search(query="Q", top_k=5, session_id="s1")  # timeout
    await kernel.search(query="Q", top_k=5, session_id="s1")  # cooldown trip
    await kernel.search(query="Q", top_k=5, session_id="s1")  # cooldown skip
    reasons = [e.get("skipped") for e in log.events]
    assert "embed_timeout" in reasons
    assert "embed_cooldown" in reasons
    for event in log.events:
        assert event["event"] == "search"
        assert event["candidates"] == 0


async def test_embed_error_logs_skipped_reason() -> None:
    emb = _ErrorEmbed(ValueError("bad"))
    kernel = _kernel(_RecallDB([]), embedding=emb)
    log = _CaptureRecallLog()
    kernel._recall_log = log
    await kernel.search(query="Q", top_k=5, session_id="s1")
    assert log.events and log.events[0]["skipped"] == "embed_error"


async def test_normal_search_event_has_no_skipped_key() -> None:
    kernel = _kernel(_RecallDB([_row("A", 0.9)]))
    log = _CaptureRecallLog()
    kernel._recall_log = log
    await kernel.search(query="Q", top_k=5, session_id="s1")
    assert log.events
    assert "skipped" not in log.events[0]  # backward compatible


async def test_cooldown_skips_db_and_write_still_embeds() -> None:
    emb = _AlwaysSlowEmbed()
    db = _RecallDB([_row("A", 0.9)])
    kernel = _kernel(
        db,
        embedding=emb,
        recall_embed_timeout_ms=100,
        recall_network_cooldown_seconds=60.0,
    )
    await kernel.search(query="Q", top_k=5, session_id="s1")  # t1
    await kernel.search(query="Q", top_k=5, session_id="s1")  # trip
    assert kernel._embed_down_until > 0.0
    db_reads = (db.search_calls, db.expansion_calls)
    assert db_reads == (0, 2)  # Expansion was exercised before cooling.
    embed_calls = emb.calls
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    assert (db.search_calls, db.expansion_calls) == db_reads
    assert emb.calls == embed_calls

    # Write path keeps embedding during a read cooldown.
    doc_id = await kernel.ingest(
        "hello", session_id="s1", user_id="123", platform="test"
    )
    assert doc_id
    assert emb.calls == embed_calls + 1  # embed_one ran for the write
    assert db.insert_calls == 1


# ----------------------------------------------------------------------
# network budget basics (timeout -> degrade, 500 no cooldown, 429 short)
# ----------------------------------------------------------------------


class _BlockedEmbedding(_StubEmbedding):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.finish_cleanup = asyncio.Event()
        self.finish_cleanup.set()
        self.cleaned_up = asyncio.Event()

    async def embed_one(self, text):
        self.started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            self.cancelled.set()
            await self.finish_cleanup.wait()
            self.cleaned_up.set()
            raise


async def test_embedding_budget_expires_while_expansion_is_pending() -> None:
    emb = _BlockedEmbedding()
    db = _RecallDB([_row("A", 0.9)])
    kernel = _kernel(db, embedding=emb, recall_embed_timeout_ms=100)

    async def expand(*args):
        # Expansion stays pending until the embedding budget cancels the call.
        # The outer bound only prevents hangs if that cancellation never happens.
        await asyncio.wait_for(emb.cleaned_up.wait(), 2)
        assert emb.started.is_set() and emb.cancelled.is_set()
        return [], []

    kernel._derive_expanded_users = expand
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    assert kernel._embed_timeout_streak == 1 and db.search_calls == 0


async def test_embedding_completed_in_budget_survives_slow_expansion() -> None:
    embedding_finished = asyncio.Event()

    class FastEmbedding(_StubEmbedding):
        async def embed_one(self, text):
            result = await super().embed_one(text)
            embedding_finished.set()
            return result

    kernel = _kernel(
        _RecallDB([_row("A", 0.9)]),
        embedding=FastEmbedding(),
        recall_embed_timeout_ms=100,
    )

    async def expand(*args):
        await asyncio.wait_for(embedding_finished.wait(), 2)
        # Let expansion outlast the embedding budget without asserting on time.
        await asyncio.sleep(2 * kernel.config.recall_embed_timeout_ms / 1000)
        return [], []

    kernel._derive_expanded_users = expand
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert [item.content for item in items] == ["内容-A"]
    assert kernel._embed_timeout_streak == 0


async def test_expansion_failure_drains_already_timed_out_embedding() -> None:
    emb = _BlockedEmbedding()
    kernel = _kernel(_RecallDB([]), embedding=emb, recall_embed_timeout_ms=100)
    loop = asyncio.get_running_loop()
    prior_tasks = asyncio.all_tasks()
    prior_handler = loop.get_exception_handler()
    loop_errors = []

    async def expand(*args):
        # Search launches its embedding task before entering expansion. Wait
        # for it to finish without reading the result, to exercise cleanup of
        # an already completed exceptional task, not just cancellation.
        (task,) = asyncio.all_tasks() - prior_tasks
        done, _ = await asyncio.wait((task,), timeout=2)
        assert task in done and emb.cleaned_up.is_set()
        raise ValueError("expansion failed")

    kernel._derive_expanded_users = expand
    loop.set_exception_handler(lambda _loop, context: loop_errors.append(context))
    try:
        try:
            await kernel.search(query="Q", top_k=5, session_id="s1")
        except ValueError as exc:
            assert str(exc) == "expansion failed"
        else:
            raise AssertionError("search must propagate the expansion failure")
        gc.collect()
        assert not loop_errors
        assert not (asyncio.all_tasks() - prior_tasks)
    finally:
        loop.set_exception_handler(prior_handler)


async def test_search_cancellation_waits_for_inflight_embedding_cleanup() -> None:
    emb = _BlockedEmbedding()
    emb.finish_cleanup.clear()
    kernel = _kernel(_RecallDB([]), embedding=emb)

    async def expand(*args):
        await asyncio.Future()

    kernel._derive_expanded_users = expand
    search = asyncio.create_task(kernel.search(query="Q", top_k=5, session_id="s1"))
    try:
        await asyncio.wait_for(emb.started.wait(), 2)
        search.cancel()
        await asyncio.wait_for(emb.cancelled.wait(), 2)
        assert not search.done()
    finally:
        emb.finish_cleanup.set()
        try:
            await search
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("search must propagate caller cancellation")
    assert emb.cleaned_up.is_set()


async def test_rerank_timeout_degrades_then_cools_down() -> None:
    rerank = _SlowRerank()
    kernel = _kernel(
        _RecallDB([_row("A", 0.9), _row("B", 0.8)]),
        rerank=rerank,
        recall_rerank_timeout_ms=100,
        recall_network_cooldown_seconds=60.0,
    )
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert [i.content for i in items] == ["内容-A", "内容-B"]
    assert kernel._rerank_down_until == 0.0
    await kernel.search(query="Q", top_k=5, session_id="s1")
    assert kernel._rerank_down_until > 0.0
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert rerank.calls == 2
    assert all(i.score == i.metadata["relevance"] for i in items)


async def test_embed_timeout_skips_recall_then_cools_down() -> None:
    emb = _AlwaysSlowEmbed()
    kernel = _kernel(
        _RecallDB([_row("A", 0.9)]),
        embedding=emb,
        recall_embed_timeout_ms=100,
        recall_network_cooldown_seconds=60.0,
    )
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    assert kernel._embed_down_until == 0.0
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    assert kernel._embed_down_until > 0.0
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    assert emb.calls == 2


async def test_rerank_500_does_not_cool_down() -> None:
    rerank = _HttpErrorRerank(500)
    kernel = _kernel(
        _RecallDB([_row("A", 0.9), _row("B", 0.8)]),
        rerank=rerank,
        recall_network_cooldown_seconds=60.0,
    )
    items = await kernel.search(query="Q", top_k=5, session_id="s1")
    assert [i.content for i in items] == ["内容-A", "内容-B"]
    assert kernel._rerank_down_until == 0.0
    await kernel.search(query="Q", top_k=5, session_id="s1")
    assert rerank.calls == 2


async def test_rerank_429_cools_down_immediately() -> None:
    rerank = _HttpErrorRerank(429)
    kernel = _kernel(
        _RecallDB([_row("A", 0.9)]),
        rerank=rerank,
        recall_network_cooldown_seconds=60.0,
    )
    await kernel.search(query="Q", top_k=5, session_id="s1")
    assert 0.0 < kernel._rerank_down_until - time.monotonic() <= 10.0
    await kernel.search(query="Q", top_k=5, session_id="s1")
    assert rerank.calls == 1


async def test_late_429_keeps_existing_503_deadline() -> None:
    for lane in ("embed", "rerank"):
        started = {query: asyncio.Event() for query in ("503", "429")}
        release = {query: asyncio.Event() for query in started}

        class GatedErrors(_StubEmbedding):
            async def embed_one(self, text, *, started=started, release=release):
                self.calls += 1
                if text in started:
                    started[text].set()
                    await release[text].wait()
                status = 429 if text == "standalone" else int(text)
                request = httpx.Request("POST", "https://example.invalid")
                response = httpx.Response(status, request=request)
                raise httpx.HTTPStatusError(
                    "upstream", request=request, response=response
                )

            async def rerank(self, query, documents, top_k=10):
                return await self.embed_one(query)

        errors = GatedErrors()
        options = {"embedding" if lane == "embed" else "rerank": errors}
        kernel = _kernel(_RecallDB([_row("A", 0.9)]), **options)
        deadline_field = f"_{lane}_down_until"

        async def search(query, kernel=kernel):
            return await kernel.search(query=query, top_k=1, session_id="s1")

        pending = {query: asyncio.create_task(search(query)) for query in started}
        try:
            for event in started.values():
                await asyncio.wait_for(event.wait(), 2)
            release["503"].set()
            await pending["503"]
            deadline = getattr(kernel, deadline_field)
            assert deadline - time.monotonic() > 10.0

            release["429"].set()
            await pending["429"]
            assert getattr(kernel, deadline_field) == deadline
        finally:
            for event in release.values():
                event.set()
            await asyncio.gather(*pending.values())

        calls = errors.calls
        await search("standalone")  # still cooling from the 503
        assert errors.calls == calls
        setattr(kernel, deadline_field, time.monotonic() - 1)
        await search("standalone")
        assert errors.calls == calls + 1
        assert 0.0 < getattr(kernel, deadline_field) - time.monotonic() <= 10.0


# ----------------------------------------------------------------------
# exception classification helpers
# ----------------------------------------------------------------------


def test_upstream_unreachable_classification() -> None:
    request = httpx.Request("POST", "https://example.invalid/rerank")

    def status_error(code: int) -> httpx.HTTPStatusError:
        return httpx.HTTPStatusError(
            "x", request=request, response=httpx.Response(code, request=request)
        )

    assert _vector_ops.is_upstream_unreachable(asyncio.TimeoutError())
    assert _vector_ops.is_upstream_unreachable(httpx.ConnectError("down"))
    assert _vector_ops.is_upstream_unreachable(httpx.ReadError("reset"))
    assert _vector_ops.is_upstream_unreachable(status_error(429))
    assert _vector_ops.is_upstream_unreachable(status_error(503))
    assert not _vector_ops.is_upstream_unreachable(status_error(500))
    assert not _vector_ops.is_upstream_unreachable(status_error(400))
    assert not _vector_ops.is_upstream_unreachable(ValueError("parse"))


def test_decoding_error_is_not_cooled() -> None:
    # Pure response-decode failures must not cool down (module header policy).
    assert not _vector_ops.is_upstream_unreachable(httpx.DecodingError("parse"))


def test_http_error_cause_walk() -> None:
    wrapped = httpx.HTTPError("retry exhausted")
    wrapped.__cause__ = httpx.ConnectError("down")
    assert _vector_ops.is_upstream_unreachable(wrapped)
    benign = httpx.HTTPError("retry exhausted")
    benign.__cause__ = ValueError("parse")
    assert not _vector_ops.is_upstream_unreachable(benign)
    assert not _vector_ops.is_upstream_unreachable(httpx.HTTPError("no cause"))


def _retry_error(cause: Exception) -> httpx.HTTPError:
    exc = httpx.HTTPError("retry exhausted")
    exc.__cause__ = cause
    return exc


def test_cooldown_seconds_tiers() -> None:
    request = httpx.Request("POST", "https://example.invalid/x")
    e429 = httpx.HTTPStatusError(
        "429", request=request, response=httpx.Response(429, request=request)
    )
    for exc in (e429, _retry_error(e429), _retry_error(_retry_error(e429))):
        assert _vector_ops.is_upstream_unreachable(exc)
        assert _vector_ops.cooldown_seconds_for(exc, 60.0) == 10.0
        assert _vector_ops.cooldown_seconds_for(exc, 5.0) == 5.0
        assert _vector_ops.cooldown_seconds_for(exc, 0.0) == 0.0
    e503 = httpx.HTTPStatusError(
        "503", request=request, response=httpx.Response(503, request=request)
    )
    assert _vector_ops.cooldown_seconds_for(_retry_error(e503), 60.0) == 60.0
    subclass = httpx.DecodingError("not a retry wrapper")
    subclass.__cause__ = e429
    assert not _vector_ops.is_upstream_unreachable(subclass)
    assert _vector_ops.cooldown_seconds_for(subclass, 60.0) == 60.0
    assert _vector_ops.cooldown_seconds_for(asyncio.TimeoutError(), 60.0) == 60.0
    assert _vector_ops.cooldown_seconds_for(asyncio.TimeoutError(), 0.0) == 0.0


# ----------------------------------------------------------------------
# embed_query vs embed_one (read side raise, write side fail-open)
# ----------------------------------------------------------------------


class _FakeEmbedClient:
    def __init__(self, exc=None, result=None):
        self.exc = exc
        self.result = result if result is not None else [1.0]
        self.calls = 0

    async def embed(self, text):
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        return self.result


async def test_embed_client_timeouts_follow_consecutive_gate() -> None:
    client = _FakeEmbedClient()
    kernel = _kernel(
        _RecallDB([_row("A", 0.9)]), embedding=EmbeddingService(client, dims=1)
    )
    log = _CaptureRecallLog()
    kernel._recall_log = log

    client.exc = httpx.ReadTimeout("client timed out")
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    assert kernel._embed_timeout_streak == 1 and kernel._embed_down_until == 0.0
    assert log.events[-1]["skipped"] == "embed_timeout"

    client.exc = None
    assert await kernel.search(query="Q", top_k=5, session_id="s1")
    assert kernel._embed_timeout_streak == 0

    client.exc = _retry_error(_retry_error(httpx.ConnectTimeout("client timed out")))
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    assert kernel._embed_timeout_streak == 1 and kernel._embed_down_until == 0.0
    assert log.events[-1]["skipped"] == "embed_timeout"

    client.exc = httpx.ReadTimeout("client timed out again")
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    assert kernel._embed_down_until > time.monotonic()
    assert await kernel.search(query="Q", top_k=5, session_id="s1") == []
    assert client.calls == 4 and log.events[-1]["skipped"] == "embed_cooldown"


async def test_rerank_client_timeouts_follow_consecutive_gate() -> None:
    rerank = _FlakyRerank(
        [
            httpx.ReadTimeout("client timed out"),
            [(0, 0.8)],
            _retry_error(httpx.ConnectTimeout("client timed out")),
            httpx.ReadTimeout("client timed out again"),
        ]
    )
    kernel = _kernel(_RecallDB([_row("A", 0.5)]), rerank=rerank)

    for score, streak in ((0.5, 1), (0.8, 0), (0.5, 1)):
        items = await kernel.search(query="Q", top_k=5, session_id="s1")
        assert items[0].score == score
        assert (
            kernel._rerank_timeout_streak == streak and kernel._rerank_down_until == 0.0
        )
    assert (await kernel.search(query="Q", top_k=5, session_id="s1"))[0].score == 0.5
    assert kernel._rerank_down_until > time.monotonic()
    assert (await kernel.search(query="Q", top_k=5, session_id="s1"))[0].score == 0.5
    assert rerank.calls == 4


async def test_embed_query_reraises_unreachable() -> None:
    svc = EmbeddingService(_FakeEmbedClient(exc=httpx.ConnectError("down")), dims=1)
    try:
        await svc.embed_query("q")
    except httpx.ConnectError:
        return
    raise AssertionError("embed_query must re-raise unreachable upstream errors")


async def test_embed_query_ordinary_error_returns_none() -> None:
    svc = EmbeddingService(_FakeEmbedClient(exc=ValueError("bad")), dims=1)
    assert await svc.embed_query("q") is None


async def test_embed_one_stays_fail_open() -> None:
    svc = EmbeddingService(_FakeEmbedClient(exc=httpx.ConnectError("down")), dims=1)
    assert await svc.embed_one("q") is None
    svc_ok = EmbeddingService(_FakeEmbedClient(result=[1.0]), dims=1)
    assert await svc_ok.embed_one("q") == [1.0]


async def test_kira_embedding_client_empty_raises() -> None:
    class _HostEmpty:
        async def embed(self, texts):
            return []

    try:
        await KiraEmbeddingClient(_HostEmpty()).embed("t")
    except RuntimeError:
        return
    raise AssertionError("empty host embedding result must raise RuntimeError")


# ----------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------


async def _run_async_tests() -> None:
    await test_invoke_rerank_sigmoid_mode()
    await test_invoke_rerank_passthrough_mode()
    await test_rerank_sigmoid_mode_is_snapshotted_before_request()
    await test_rerank_real_zero_wins_tie_with_missing_score()
    await test_invoke_rerank_rejects_non_finite_scores()
    await test_invoke_rerank_rejects_bad_index()
    await test_invoke_rerank_bad_result_fails_open_in_search()
    await test_modes_passthrough_and_sentinel_off()
    await test_modes_sigmoid_and_sentinel_on()
    await test_empty_result_fails_open_both_modes()
    await test_partial_result_threshold_filters_off_sentinel()
    await test_threshold_applies_to_passthrough_score()
    await test_rerank_success_overrides_rrf_threshold()
    await test_sentinel_not_boosted_by_decay_off()
    await test_sentinel_not_boosted_by_decay_on()
    await test_embed_timeout_success_timeout_no_cooldown()
    await test_embed_streak_follows_completion_despite_blocked_expansion()
    await test_rerank_timeout_success_timeout_no_cooldown()
    await test_embed_non_network_error_does_not_cool()
    await test_embed_window_expires_and_rewarns()
    await test_rerank_window_expiry_retries()
    await test_cooldown_keeps_candidates_for_dedup()
    await test_cooldown_skip_does_not_set_absolute_score()
    await test_zero_cooldown_never_disables_or_warns_cooling()
    await test_hot_disable_clears_existing_cooldowns()
    await test_hot_disable_during_embedding_retries_rerank()
    await test_early_exit_logs_skipped_reason()
    await test_embed_error_logs_skipped_reason()
    await test_normal_search_event_has_no_skipped_key()
    await test_cooldown_skips_db_and_write_still_embeds()
    await test_embedding_budget_expires_while_expansion_is_pending()
    await test_embedding_completed_in_budget_survives_slow_expansion()
    await test_expansion_failure_drains_already_timed_out_embedding()
    await test_search_cancellation_waits_for_inflight_embedding_cleanup()
    await test_rerank_timeout_degrades_then_cools_down()
    await test_embed_timeout_skips_recall_then_cools_down()
    await test_rerank_500_does_not_cool_down()
    await test_rerank_429_cools_down_immediately()
    await test_late_429_keeps_existing_503_deadline()
    await test_embed_client_timeouts_follow_consecutive_gate()
    await test_rerank_client_timeouts_follow_consecutive_gate()
    await test_embed_query_reraises_unreachable()
    await test_embed_query_ordinary_error_returns_none()
    await test_embed_one_stays_fail_open()
    await test_kira_embedding_client_empty_raises()


def main() -> None:
    test_sigmoid_values_and_monotonic()
    test_default_threshold_and_new_keys()
    test_schema_json_matches_model_fields()
    test_upstream_unreachable_classification()
    test_decoding_error_is_not_cooled()
    test_http_error_cause_walk()
    test_cooldown_seconds_tiers()
    asyncio.run(_run_async_tests())
    print("ALL PASS")


if __name__ == "__main__":
    sys.exit(main())
