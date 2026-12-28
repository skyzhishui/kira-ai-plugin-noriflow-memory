"""Embedding service: batch computation on write (fail-open) + background backfill task.

Design (see dev plan section 9.1):
- on write: inside the retain async path, compute once for the single
  summary and once for the facts batch, stored alongside the rows; compute
  failure does not block the write (the in-row embedding is set to NULL; a
  row without a vector skips semantic retrieval but keeps scalar search);
- backfill task: a plugin background asyncio periodic task scans rows with
  embedding IS NULL in three tables (memory_chat_summary, memory_fact_raw,
  memory_fact_cluster) plus a search_text tokenization pass and backfills;
- server side: reuses the KiraAI provider system default_embedding (OpenAI
  compatible /v1/embeddings; dimension validated by plugin config embedding_dims).

Network cooldown policy (shared by the read-side recall / rerank calls, see
the cooldown fields on memory_kernel):
    Cooldown only targets upstreams that are unreachable or timing out; a
    4xx / parse / programming error on a single query only affects that
    round. The judgment is centralized in ``is_upstream_unreachable``:
    transport-layer exceptions (connect/read/write/timeout), asyncio timeout,
    429/502/503/504 (including the wrapped exception after client retry
    exhaustion) count as upstream unreachable; everything else counts as a
    single-request problem and does not cool down. Threshold and window
    tiers: a single timeout only affects that round (long queries are
    common), and two consecutive timeouts enter kernel-wide cooldown (streak
    counting lives in the kernel); an explicit non-timeout upstream failure
    cools down immediately; 429 uses a shorter window (see
    ``cooldown_seconds_for``). Cooldown belongs to the plugin's kernel
    instance: once one session trips it, every session using that kernel
    skips the same call for the whole window. Independent kernels do not
    share state; reloads and restarts reset it. A cooldown of 0 disables it.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING

import httpx
from core.logging_manager import get_logger

from .config import LocalMemoryConfig
from .db import (
    CHAT_SUMMARY_TABLE,
    FACT_CLUSTER_TABLE,
    FACT_RAW_TABLE,
    MemoryDatabase,
    build_search_text,
)

if TYPE_CHECKING:
    from .clients import KiraEmbeddingClient

logger = get_logger("noriflow_memory.vector", "cyan")

_TIMEOUT_EXCS = (asyncio.TimeoutError, httpx.TimeoutException)

# Transport-layer exceptions meaning the upstream is unreachable. Deliberately
# narrowed (instead of the whole httpx.TransportError): httpx.DecodingError is
# a pure response-parse failure (a subclass of RequestError / historically of
# TransportError) and must NOT cool down, matching the module header policy.
_TRANSPORT_EXCS: tuple[type[BaseException], ...] = (
    *_TIMEOUT_EXCS,
    httpx.NetworkError,  # connect/read/write/close errors
    httpx.RemoteProtocolError,  # peer closed the connection mid-response
    httpx.ProxyError,
)


def _unwrap_retry_error(exc: BaseException) -> BaseException:
    # Only the bare HTTPError is the retry-exhaustion wrapper.
    if type(exc) is httpx.HTTPError:
        seen: set[int] = set()
        while type(exc) is httpx.HTTPError and exc.__cause__ is not None:
            if id(exc) in seen:
                break
            seen.add(id(exc))
            exc = exc.__cause__
    return exc


def is_upstream_timeout(exc: BaseException) -> bool:
    """Whether the local budget or the upstream client timed out."""
    return isinstance(_unwrap_retry_error(exc), _TIMEOUT_EXCS)


def is_upstream_unreachable(exc: BaseException) -> bool:
    """Whether the exception means "upstream unreachable" (the only trigger for
    network cooldown).

    - transport-layer (connect/read/write/protocol/timeout) and asyncio
      timeout -> True;
    - HTTPStatusError 429 / 502 / 503 / 504 -> True (rate limit or gateway
      unavailable);
    - a bare ``httpx.HTTPError`` raised after client retry exhaustion -> walk
      ``__cause__``;
    - everything else (4xx parameter/auth errors, ValueError/TypeError and
      other parse/programming errors) -> False.
    """
    exc = _unwrap_retry_error(exc)
    if isinstance(exc, _TRANSPORT_EXCS):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        # 429/502/503/504 = rate limit or gateway unavailable (an upstream-wide
        # problem). 500 does not cool down: many compatible gateways answer a
        # single over-long/unsupported query with 500 instead of 400, and
        # cooling down on it would stall recall for every session because of
        # one bad query.
        return code == 429 or code in (502, 503, 504)
    return False


def cooldown_seconds_for(exc: BaseException, base_seconds: float) -> float:
    """Cooldown window tiering: 429 rate limit uses a shorter window (transient
    congestion); transport/timeout uses the full window (the upstream may
    genuinely be unreachable). A base of 0 disables cooldown (returns 0)."""
    exc = _unwrap_retry_error(exc)
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
        return min(base_seconds, 10.0)
    return base_seconds


class EmbeddingService:
    """Vector computation service (fail-open semantics on the write path).

    Attributes:
        client: KiraEmbeddingClient instance; None means embedding is
            unavailable (default_embedding not configured); every computation
            returns None and the in-row vector is set to NULL.
        dims: Vector dimension (for write validation).
    """

    def __init__(
        self,
        client: KiraEmbeddingClient | None,
        dims: int = 1024,
    ) -> None:
        """Initialize.

        Args:
            client: Embedding client (may be None, meaning the service is unavailable).
            dims: Vector dimension (must match the schema vector column).
        """
        self.client = client
        self.dims = dims

    @property
    def available(self) -> bool:
        """Whether the embedding service is available."""
        return self.client is not None

    async def embed_one(self, text: str) -> list[float] | None:
        """Vectorize a single text (fail-open: any failure returns None, never raises).

        Args:
            text: Text to encode (empty string returns None directly without a request).

        Returns:
            Vector; None when the service is unavailable / the request fails /
            the dimension mismatches.
        """
        if self.client is None or not text.strip():
            return None
        try:
            vec = await self.client.embed(text)
        except Exception:
            logger.warning(
                "embedding 计算失败（行内向量置 NULL，待补算）", exc_info=True
            )
            return None
        return self._validate(vec)

    async def embed_query(self, text: str) -> list[float] | None:
        """Read-side single query vectorization (used only by recall).

        Return contract (lets the kernel distinguish the cooldown scope, see
        the module header "Network cooldown policy"):
        - upstream unreachable (``is_upstream_unreachable``): **re-raise as-is**
          so the kernel can enter its cooldown window;
        - a single query's 4xx / parse / programming error: log a warning and
          return None (skip only this round).

        Recall sits on the user-message reply critical path; the write-side
        ``embed_one`` / ``embed_batch`` keep the full fail-open semantics (any
        failure returns None and never raises) so retain/backfill are
        unaffected.
        """
        if self.client is None or not text.strip():
            return None
        try:
            vec = await self.client.embed(text)
        except Exception as exc:
            if is_upstream_unreachable(exc):
                raise
            logger.warning(
                "recall query 向量化失败（单条非网络错误，仅本轮跳过召回，不冷却）",
                exc_info=True,
            )
            return None
        return self._validate(vec)

    async def embed_batch(self, texts: list[str]) -> list[list[float] | None]:
        """Vectorize texts in batch (fail-open: on call failure the whole batch returns None placeholders).

        One embeddings request carries the whole batch (per retain turn the
        facts are typically 0-5 plus one summary, so the batch size is
        controllable); on request failure the whole batch is set to None and
        covered by the backfill task, never blocking the write.

        Args:
            texts: Text list to encode (empty elements return None placeholders).

        Returns:
            A list of the same length as the input; unavailable/failed elements are None.
        """
        if self.client is None:
            return [None] * len(texts)

        results: list[list[float] | None] = [None] * len(texts)
        indexes = [i for i, t in enumerate(texts) if t.strip()]
        if not indexes:
            return results

        try:
            vectors = await self.client.embed_batch([texts[i] for i in indexes])
        except Exception:
            logger.warning(
                "embedding 批量计算失败（%d 条置 NULL，待补算）",
                len(indexes),
                exc_info=True,
            )
            return results

        # Return-shape defense (also treated as fail-open, aligned with the
        # exception semantics above): some OpenAI-compatible gateways return
        # lists with mismatched counts or null entries on failure — the
        # post-processing runs outside the try block, so an unguarded
        # out-of-range/None entry would blow up the call chain (backfill
        # task stalled for a whole round, retain batch raised), and would
        # recur every cycle while the server response shape stays unchanged.
        if not isinstance(vectors, list) or len(vectors) != len(indexes):
            logger.warning(
                "embedding 批量返回条数不符（期望 %d 实得 %s），整批置 NULL 待补算",
                len(indexes),
                len(vectors) if isinstance(vectors, list) else type(vectors).__name__,
            )
            return results
        for pos, i in enumerate(indexes):
            results[i] = self._validate(vectors[pos])
        return results

    def _validate(self, vec: list[float]) -> list[float] | None:
        """Dim check (mismatch or None -> None so the vector column never
        rejects an insert and blocks the write path).

        Non-list/tuple shapes (a misbehaving gateway response) also map to
        None — this method must never raise (fail-open contract); a
        TypeError from len() would otherwise break the embed_one /
        embed_batch callers.
        """
        if vec is None or not isinstance(vec, (list, tuple)):
            return None
        if len(vec) != self.dims:
            logger.warning(
                "embedding 维度不符（期望 %d 实得 %d），行内置 NULL",
                self.dims,
                len(vec),
            )
            return None
        return vec


class EmbeddingBackfillTask:
    """Background embedding backfill task: periodically scans NULL-vector rows in three tables
    (memory_chat_summary, memory_fact_raw, memory_fact_cluster) plus a search_text
    tokenization pass, and backfills.

    Lifecycle owned by the plugin (initialize() in main.py starts it /
    terminate() stops it); a single-batch failure only logs a warning and
    defers to the next cycle; the task loop itself never exits.
    """

    def __init__(
        self,
        db: MemoryDatabase,
        service: EmbeddingService,
        config: LocalMemoryConfig,
    ) -> None:
        """Initialize.

        Args:
            db: Memory store access layer.
            service: Embedding service (the task just idles when unavailable).
            config: Backfill interval/batch-size config.
        """
        self._db = db
        self._service = service
        self._config = config
        self._task: asyncio.Task | None = None

    @property
    def running(self) -> bool:
        """Whether the task is running."""
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        """Start the background task (idempotent: skipped when already running)."""
        if self.running:
            return
        self._task = asyncio.create_task(self._run(), name="memory-embedding-backfill")
        logger.info(
            "embedding 补算任务已启动: interval=%ss batch=%d",
            self._config.backfill_interval_seconds,
            self._config.backfill_batch_size,
        )

    async def stop(self) -> None:
        """Stop the background task (idempotent, waits for the current loop to exit)."""
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None
        logger.info("embedding 补算任务已停止")

    async def _run(self) -> None:
        """Task main loop: periodically runs backfill; exceptions only log, never exit."""
        while True:
            await asyncio.sleep(self._config.backfill_interval_seconds)
            try:
                await self.run_once()
            except Exception:
                logger.warning(
                    "embedding 补算周期执行失败（顺延下周期）", exc_info=True
                )

    async def run_once(self) -> int:
        """Run one backfill round (search_text tokenization pass + vector backfill on three tables).

        The search_text pass runs first and does not depend on the embedding
        service (pure Python tokenization + UPDATE; it must be backfilled
        even when the service is unavailable, the BM25 path's availability
        should not be held hostage by the vector service state); the cluster
        table runs last: new clusters inherit vectors from raw facts when
        created, so backfilling raw before cluster lets the cluster backfill
        cover the window where a raw vector was still missing at cluster
        creation (otherwise that cluster stays NULL forever, invisible to
        candidate retrieval, and synonymous facts would keep creating clusters).

        Returns:
            Number of rows successfully backfilled this round.
        """
        filled = 0
        try:
            filled += await self._backfill_search_text()
        except Exception:
            logger.warning("search_text 分词回填失败（顺延下周期）", exc_info=True)

        if not self._service.available:
            return filled

        for table in (CHAT_SUMMARY_TABLE, FACT_RAW_TABLE, FACT_CLUSTER_TABLE):
            rows = await self._db.fetch_missing_embeddings(
                table, self._config.backfill_batch_size
            )
            if not rows:
                continue
            vectors = await self._service.embed_batch([text for _, text in rows])
            table_filled = 0
            for (row_id, _), vec in zip(rows, vectors, strict=False):
                if vec is None:
                    continue
                await self._db.update_embedding(table, row_id, vec)
                table_filled += 1
            filled += table_filled
            if table_filled:
                logger.info(
                    "embedding 补算: %s 扫描 %d 行，回填 %d 行",
                    table,
                    len(rows),
                    table_filled,
                )
        return filled

    async def _backfill_search_text(self) -> int:
        """Scan summary-table rows with search_text IS NULL and backfill their tokenization (legacy migration 006 data).

        Pure Python tokenization + UPDATE (no API calls); the scan batch is
        amplified 8x (default 64->512/cycle; the embedding pass keeps its
        original batch constrained by API throughput).

        Returns:
            Number of rows backfilled this round.
        """
        scan_limit = self._config.backfill_batch_size * 8
        rows = await self._db.fetch_missing_search_text(scan_limit)
        if not rows:
            return 0
        filled = 0
        for row_id, text in rows:
            await self._db.update_search_text(row_id, build_search_text(text or ""))
            filled += 1
        logger.info("search_text 分词回填: 扫描 %d 行，回填 %d 行", len(rows), filled)
        return filled
