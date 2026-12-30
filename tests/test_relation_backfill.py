"""Existing-relation backfill + relation-graph data-layer tests (python direct-run, no pytest dependency).

Coverage (v1.8.0 relation-graph pane companion, isomorphic with the upstream nori tests):
- build_directory: ambiguous names skipped wholesale, bot explicitly entered into the directory (wildcard platform);
- RelationBackfill.run: in-batch name pre-filter (batches with no resolvable names skip the LLM),
  row construction (evidence_key=backfill|cluster-id, bot-edge detection, min_evidence passthrough,
  occurred_at taken from the cluster value), validation-chain drops (unknown cluster / subject locked to owner / object locked to
  directory / label form locked to source statement / platform consistency / label out-of-range), duplicate structural keys within a batch keep the first row,
  per-batch failure counting continues, bot-owned clusters are not sources, progress callback;
- BackfillController: rejects a second start while running, flips state on completion, factory
  exception/None means unavailable, stop is idempotent;
- webui_store.fetch_relation_graph: node assembly (platform:uid composite key,
  unnamed falls back to uid, bot annotation, degree) + stats.

Run (plugin dir):
    python tests/test_relation_backfill.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import types
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _harness import load_module  # noqa: E402

PLUGIN_DIR = Path(__file__).resolve().parent.parent

_backfill = load_module("relation_backfill")
_entity_edge = load_module("entity_edge")
_webui_store = load_module("webui_store")

RelationBackfill = _backfill.RelationBackfill
BackfillController = _backfill.BackfillController
build_directory = _backfill.build_directory
fetch_relation_graph = _webui_store.fetch_relation_graph


# ---------------------------------------------------------------------------
#  Stubs
# ---------------------------------------------------------------------------


class _FakeDB:
    def __init__(self, clusters, alias_rows):
        self.clusters = clusters
        self.alias_rows = alias_rows
        self.edge_rows = []
        self.kv = {}
        self.last_after_id = None

    async def get_kv(self, key):
        return self.kv.get(key)

    async def set_kv(self, key, value):
        self.kv[key] = value

    async def fetch_confirmed_relation_sources(self, after_id=0, limit=None):
        self.last_after_id = after_id
        rows = [c for c in self.clusters if int(c["id"]) > after_id]
        return rows[:limit] if limit is not None else rows

    async def count_confirmed_relation_sources(self, after_id=0, exclude_user_id=""):
        return sum(
            1
            for c in self.clusters
            if int(c["id"]) > after_id and c["user_id"] != exclude_user_id
        )

    async def fetch_confirmed_relation_sources_by_ids(self, cluster_ids):
        wanted = {int(i) for i in cluster_ids}
        return [c for c in self.clusters if int(c["id"]) in wanted]

    async def fetch_alias_directory(self):
        return self.alias_rows

    async def upsert_entity_edge(self, rows, **kwargs):
        self.edge_rows.extend(rows)


class _FakeRouter:
    """LLM exit stub: pops responses in order (Exception instances are raised)."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def __call__(self, system_prompt, user_prompt):
        self.calls.append({"system": system_prompt, "user": user_prompt})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _cfg(min_evidence=2):
    return types.SimpleNamespace(
        relation_bot_edge_min_evidence=min_evidence,
        relation_label_stopwords=[],
    )


def _cluster(cid, uid, stmt, platform="qq"):
    return {
        "id": cid,
        "platform": platform,
        "user_id": uid,
        "canonical_statement": stmt,
        "occurred_at": datetime(2026, 9, 1, 12, 0, 0),
    }


def _relation(cid, subject, obj, label="姐姐", statement=None, extra=None):
    payload = {
        "cluster_id": cid,
        "subject_user_id": subject,
        "subject_display_name": "小张",
        "object_user_id": obj,
        "object_display_name": "小李",
        "label": label,
        "statement": statement or "小张说他的姐姐是小李",
        "confidence": "high",
    }
    payload.update(extra or {})
    return payload


def _backfill_of(db, router, batch_size=40):
    return RelationBackfill(
        llm_call=router,
        db=db,
        config=_cfg(3),
        bot_user_id="999",
        bot_nickname="诺里",
        batch_size=batch_size,
    )


# ---------------------------------------------------------------------------
#  Test cases
# ---------------------------------------------------------------------------

PASS = 0


def _ok(name):
    global PASS
    PASS += 1
    print(f"  ok {name}")


async def t_directory():
    d = build_directory([("qq", "1", "小王"), ("qq", "2", "小王"), ("qq", "3", "小李")])
    assert "小王" not in d, "歧义名应整名跳过"
    assert d["小李"].uid == "3"
    d2 = build_directory(
        [("qq", "1", "小李"), ("qq", "1", "小李"), ("qq", "1", "李哥")],
        bot_user_id="999",
        bot_nickname="诺里",
    )
    assert d2["小李"].uid == "1" and d2["李哥"].uid == "1"
    assert d2["诺里"].uid == "999" and d2["诺里"].platform == ""
    assert "诺里" not in build_directory([], bot_user_id="999", bot_nickname="")
    _ok("build_directory 歧义跳过 + bot 条目")


async def t_happy_path():
    db = _FakeDB(
        [_cluster(101, "100", "小张说他的姐姐是小李")], [("qq", "200", "小李")]
    )
    router = _FakeRouter([json.dumps({"relations": [_relation(101, "100", "200")]})])
    progress = []
    summary = await _backfill_of(db, router).run(progress=progress.append)
    assert summary["mode"] == "incremental"
    assert summary["clusters_total"] == 1 and summary["batches_total"] == 1
    assert summary["batches_failed"] == 0
    assert summary["relations_written"] == 1
    assert summary["relations_discarded"] == 0
    [row] = db.edge_rows
    assert row["platform"] == "qq"
    assert row["subject_uid"] == "100" and row["object_uid"] == "200"
    assert row["evidence_key"] == "backfill|101"
    # Backfill channel: hitting an existing edge only refreshes without
    # scoring (live extraction does not pass it, default still scores)
    assert row["count_on_conflict"] is False
    assert row["occurred_at"] == datetime(2026, 9, 1, 12, 0, 0)
    assert row["is_bot_edge"] is False and row["min_evidence"] == 3
    assert len(progress) == 1 and progress[0]["done"] == 1
    assert "诺里" in router.calls[0]["system"]
    assert "#101 [qq] uid=100：" in router.calls[0]["user"]
    assert "小李=qq:200" in router.calls[0]["user"]
    _ok("run 正常路径（行构造/进度/提示词）")


async def t_bot_edge_and_owner_skipped():
    db = _FakeDB(
        [_cluster(1, "999", "诺里自己的陈述"), _cluster(2, "100", "我姐姐就是诺里")],
        [("qq", "200", "小李")],
    )
    router = _FakeRouter(
        [
            json.dumps(
                {
                    "relations": [
                        _relation(
                            2,
                            "100",
                            "999",
                            statement="我姐姐就是诺里",
                            extra={"object_display_name": "诺里"},
                        )
                    ]
                }
            )
        ]
    )
    summary = await _backfill_of(db, router).run()
    assert summary["clusters_total"] == 1, "bot 名下簇不作源"
    [row] = db.edge_rows
    assert row["object_uid"] == "999" and row["is_bot_edge"] is True
    assert row["platform"] == "qq"
    _ok("bot 边判定 + bot 名下簇剔除")


async def t_validation_chain():
    stmt = "小张说他的表姐是小李"
    db = _FakeDB([_cluster(101, "100", stmt)], [("qq", "200", "小李")])
    router = _FakeRouter(
        [
            json.dumps(
                {
                    "relations": [
                        _relation(999, "100", "200", label="表姐", statement=stmt),
                        _relation(101, "777", "200", label="表姐", statement=stmt),
                        _relation(101, "100", "888", label="表姐", statement=stmt),
                        _relation(101, "100", "200", label="姐姐", statement=stmt),
                        _relation(
                            101, "100", "200", label="一个超长的关系词", statement=stmt
                        ),
                        _relation(101, "100", "200", label="表姐", statement=stmt),
                    ]
                }
            )
        ]
    )
    summary = await _backfill_of(db, router).run()
    assert summary["relations_written"] == 1, summary
    assert summary["relations_discarded"] == 5
    assert db.edge_rows[0]["relation_label"] == "表姐"
    _ok("校验链逐条丢弃")


async def t_platform_mismatch():
    db = _FakeDB(
        [_cluster(101, "100", "小张说他的姐姐是小李", platform="web")],
        [("qq", "200", "小李")],
    )
    router = _FakeRouter([json.dumps({"relations": [_relation(101, "100", "200")]})])
    summary = await _backfill_of(db, router).run()
    assert summary["relations_written"] == 0 and summary["relations_discarded"] == 1
    _ok("平台不一致丢弃（bot 通配除外）")


async def t_dup_struct_key():
    db = _FakeDB(
        [_cluster(101, "100", "小张说他的姐姐是小李")], [("qq", "200", "小李")]
    )
    router = _FakeRouter(
        [
            json.dumps(
                {
                    "relations": [
                        _relation(101, "100", "200"),
                        _relation(101, "100", "200", extra={"confidence": "medium"}),
                    ]
                }
            )
        ]
    )
    summary = await _backfill_of(db, router).run()
    assert summary["relations_written"] == 1 and summary["relations_discarded"] == 1
    _ok("同批重复结构键留首条")


async def t_batch_skip_and_fail():
    db = _FakeDB(
        [
            _cluster(1, "100", "他喜欢打篮球"),
            _cluster(2, "300", "老王说他的室友是小李"),
        ],
        [("qq", "200", "小李")],
    )
    router = _FakeRouter(
        [
            json.dumps(
                {
                    "relations": [
                        _relation(
                            2,
                            "300",
                            "200",
                            label="室友",
                            statement="老王说他的室友是小李",
                            extra={"subject_display_name": "老王"},
                        )
                    ]
                }
            ),
        ]
    )
    summary = await _backfill_of(db, router, batch_size=1).run()
    assert summary["batches_total"] == 2
    assert summary["relations_written"] == 1
    assert len(router.calls) == 1, "无可解析名的批次应跳过 LLM"
    assert db.edge_rows[0]["subject_uid"] == "300"

    db2 = _FakeDB([_cluster(1, "100", "小张说他的姐姐是小李")], [("qq", "200", "小李")])
    router2 = _FakeRouter([RuntimeError("llm down")])
    summary2 = await _backfill_of(db2, router2).run()
    assert summary2["batches_failed"] == 1 and db2.edge_rows == []
    assert db2.kv.get("relation_backfill_watermark") is None, "失败批水位不推进"

    db3 = _FakeDB([_cluster(1, "100", "小张说他的姐姐是小李")], [("qq", "200", "小李")])
    router3 = _FakeRouter(["不是 JSON"])
    summary3 = await _backfill_of(db3, router3).run()
    assert summary3["batches_failed"] == 1 and db3.edge_rows == []
    _ok("批次跳过 LLM / LLM 失败与坏输出计数继续")


async def t_watermark_and_full():
    # Incremental: the watermark stops at the failed batch, a re-run fills
    # it in; afterwards idle runs make zero LLM calls
    db = _FakeDB(
        [
            _cluster(1, "100", "小张说他的姐姐是小李"),
            _cluster(2, "300", "老王说他的室友是小李"),
        ],
        [("qq", "200", "小李")],
    )
    router = _FakeRouter(
        [
            json.dumps({"relations": [_relation(1, "100", "200")]}),
            json.dumps(
                {
                    "relations": [
                        _relation(
                            2,
                            "300",
                            "200",
                            label="室友",
                            statement="老王说他的室友是小李",
                            extra={"subject_display_name": "老王"},
                        )
                    ]
                }
            ),
        ]
    )
    bf = _backfill_of(db, router, batch_size=1)
    summary1 = await bf.run()
    assert summary1["relations_written"] == 2
    assert db.kv["relation_backfill_watermark"] == "2"
    assert len(router.calls) == 2
    # Re-run: no new clusters after watermark 2 -> idle, no LLM call
    summary2 = await bf.run()
    assert summary2["clusters_total"] == 0 and summary2["batches_total"] == 0
    assert db.last_after_id == 2
    assert len(router.calls) == 2, "水位后无新簇：空转不调 LLM"
    # New cluster 3 arrives: incremental processes only 3
    db.clusters.append(_cluster(3, "500", "小张说他的表姐是小李"))
    router.responses.append(
        json.dumps(
            {
                "relations": [
                    _relation(
                        3,
                        "500",
                        "200",
                        label="表姐",
                        statement="小张说他的表姐是小李",
                        extra={"subject_display_name": "小张"},
                    )
                ]
            }
        )
    )
    summary3 = await bf.run()
    assert summary3["clusters_total"] == 1 and summary3["relations_written"] == 1
    # Paged streaming: the incremental window starts at watermark 2 (old
    # clusters not refetched); the final empty probe after the batch pushes
    # it to 3
    assert db.last_after_id == 3
    assert db.kv["relation_backfill_watermark"] == "3"
    # Full: ignores the watermark and refetches everything (router2 has no
    # responses -- a full re-run would attempt LLM calls; here we only
    # verify the cluster-fetch surface, and a batch failing before the LLM
    # call stops without affecting the assertions)
    router2 = _FakeRouter([])
    bf2 = _backfill_of(db, router2, batch_size=1)
    summary_full = await bf2.run(force_full=True)
    assert summary_full["mode"] == "full"
    assert summary_full["clusters_total"] == 3
    assert db.last_after_id == 0
    # kv read failure degrades to full mode
    db3 = _FakeDB([_cluster(1, "100", "小张说他的姐姐是小李")], [("qq", "200", "小李")])

    async def _boom(key):
        raise RuntimeError("kv down")

    db3.get_kv = _boom
    router3 = _FakeRouter([json.dumps({"relations": [_relation(1, "100", "200")]})])
    summary4 = await _backfill_of(db3, router3).run()
    assert summary4["mode"] == "full" and summary4["relations_written"] == 1
    _ok("水位增量/全量重跑/kv 失败退化")


async def t_controller():
    db = _FakeDB([_cluster(1, "100", "小张说他的姐姐是小李")], [("qq", "200", "小李")])
    router = _FakeRouter([json.dumps({"relations": [_relation(1, "100", "200")]})])
    ctl = BackfillController(factory=lambda: _backfill_of(db, router))
    assert ctl.available() is True
    started, _ = ctl.start()
    assert started is True and ctl.state["running"] is True
    started2, msg2 = ctl.start()
    assert started2 is False and "运行" in msg2
    await asyncio.sleep(0.05)
    assert ctl.state["running"] is False
    assert ctl.state["relations"] == 1 and ctl.state["error"] == ""
    assert ctl.state["finished_at"]
    await ctl.stop()
    assert ctl.state["running"] is False

    ctl_none = BackfillController(factory=lambda: None)
    assert ctl_none.available() is False
    started3, msg3 = ctl_none.start()
    assert started3 is False and "task_router" in msg3

    def _boom():
        raise RuntimeError("wired wrong")

    assert BackfillController(factory=_boom).available() is False
    _ok("控制器启停/拒绝二次/不可用态")


def _graph_pool(edge_rows, alias_rows):
    """Graph-query stub: dispatches by SQL target table (one fetch for the edge table / one for the alias table)."""

    class _GraphPool:
        def acquire(self):
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def fetch(self, sql, *args):
            if "memory_entity_edge" in sql:
                return edge_rows
            assert "memory_entity_alias" in sql
            return alias_rows

        async def fetchval(self, sql, *args):
            # fetch_relation_graph's full-table count (the denominator of
            # the truncation notice)
            assert "count(*)" in sql and "memory_entity_edge" in sql
            return len(edge_rows)

    return _GraphPool()


async def t_graph_assembly():
    edges = [
        {
            "id": 1,
            "platform": "qq",
            "subject_uid": "100",
            "object_uid": "999",
            "subject_name": "小张",
            "object_name": "",
            "relation_label": "姐姐",
            "statement": "s",
            "status": "active",
            "confidence": "high",
            "evidence_count": 3,
            "last_seen": None,
            "occurred_at": None,
        },
    ]
    d = await fetch_relation_graph(_graph_pool(edges, []), bot_user_id="999")
    assert d["stats"]["nodes"] == 2 and d["stats"]["edges"] == 1
    assert d["stats"]["edges_shown"] == 1, "截断提示的展示计数"
    assert d["stats"]["edges_active"] == 1 and d["stats"]["edges_pending"] == 0
    by_id = {n["id"]: n for n in d["nodes"]}
    assert by_id["qq:100"]["degree"] == 1
    assert by_id["qq:999"]["is_bot"] is True
    assert by_id["qq:999"]["name"] == "999"
    assert d["edges"][0]["subject"] == "qq:100" and d["edges"][0]["object"] == "qq:999"
    _ok("fetch_relation_graph 节点组装与统计")


async def t_graph_canonical_names():
    """Read-side canonical names: latest alias > edge name (non-placeholder) > uid; edge-level endpoint names normalized in sync."""
    edges = [
        {
            "id": 1,
            "platform": "qq",
            "subject_uid": "1",
            "object_uid": "2",
            "subject_name": "未知",
            "object_name": "小李",
            "relation_label": "姐姐",
            "statement": "s",
            "status": "active",
            "confidence": "high",
            "evidence_count": 1,
            "last_seen": None,
            "occurred_at": None,
        },
        {
            "id": 2,
            "platform": "qq",
            "subject_uid": "1",
            "object_uid": "3",
            "subject_name": "旧名",
            "object_name": "用户3",
            "relation_label": "姐姐",
            "statement": "s",
            "status": "active",
            "confidence": "high",
            "evidence_count": 1,
            "last_seen": None,
            "occurred_at": None,
        },
    ]
    alias_rows = [
        {"platform": "qq", "user_id": "1", "name": "张三"},
        # placeholder names never become canonical
        {"platform": "qq", "user_id": "3", "name": "未知"},
    ]
    d = await fetch_relation_graph(_graph_pool(edges, alias_rows), bot_user_id="")
    by_uid = {n["uid"]: n["name"] for n in d["nodes"]}
    assert by_uid["1"] == "张三"  # alias beats the "unknown" placeholder
    assert by_uid["2"] == "小李"  # non-placeholder edge name kept
    assert by_uid["3"] == "3"  # both placeholders -> fall back to uid
    assert d["edges"][1]["object_name"] == "3"
    _ok("fetch_relation_graph 规范名解析（别名>边名>uid，占位名出局）")


async def t_backfill_placeholder_names():
    """Backfill write-side guard: LLM placeholder endpoint names are replaced with directory canonical names, left empty when no hit."""

    class _Router:
        def __init__(self, payload):
            self.payload = payload

        async def __call__(self, system_prompt, user_prompt):
            return json.dumps(self.payload)

    # subject/object are both placeholder names -> both take directory names
    db = _FakeDB(
        [_cluster(101, "100", "小张说他的姐姐是小李")],
        [("qq", "100", "小张"), ("qq", "200", "小李")],
    )
    router = _Router(
        {
            "relations": [
                _relation(
                    101,
                    "100",
                    "200",
                    extra={
                        "subject_display_name": "未知",
                        "object_display_name": "未知用户",
                    },
                )
            ]
        }
    )
    bf = _backfill_of(db, router)
    summary = await bf.run()
    assert summary["relations_written"] == 1
    assert db.edge_rows[0]["subject_name"] == "小张"
    assert db.edge_rows[0]["object_name"] == "小李"

    # subject has no directory name -> left empty (upsert keeps the old
    # name); object is normal
    db2 = _FakeDB(
        [_cluster(101, "100", "小张说他的姐姐是小李")],
        [("qq", "200", "小李")],
    )
    router2 = _Router(
        {
            "relations": [
                _relation(
                    101,
                    "100",
                    "200",
                    extra={"subject_display_name": "未知"},
                )
            ]
        }
    )
    await _backfill_of(db2, router2).run()
    assert db2.edge_rows[0]["subject_name"] == ""
    assert db2.edge_rows[0]["object_name"] == "小李"

    # real names pass through unchanged
    db3 = _FakeDB(
        [_cluster(101, "100", "小张说他的姐姐是小李")],
        [("qq", "200", "小李")],
    )
    await _backfill_of(
        db3, _Router({"relations": [_relation(101, "100", "200")]})
    ).run()
    assert db3.edge_rows[0]["subject_name"] == "小张"
    assert db3.edge_rows[0]["object_name"] == "小李"
    _ok("回填占位名守卫（目录顶替/未命中留空/真名透传）")


async def main() -> int:
    for case in (
        t_directory,
        t_happy_path,
        t_bot_edge_and_owner_skipped,
        t_validation_chain,
        t_platform_mismatch,
        t_dup_struct_key,
        t_batch_skip_and_fail,
        t_watermark_and_full,
        t_controller,
        t_graph_assembly,
        t_graph_canonical_names,
        t_backfill_placeholder_names,
    ):
        await case()
    print(f"ALL PASS ({PASS} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
