"""Deployment-environment loopback verification: validates this plugin's data layer against real PostgreSQL (pgvector).

Usage (on the deployment host):
    python tests/live_check.py
Optional environment variables:
    NORIFLOW_MEMORY_CONFIG  Plugin config JSON path
                            (default /data/KiraAI/data/config/plugins/kira-ai-plugin-noriflow-memory.json)

Checks:
1. Config loading and dsn
2. Connection + schema migration (idempotent)
3. Summary write / cleanup by idempotency key (memory_chat_summary two-way path)
4. Fact cluster / persona / summary maintenance queries (webui_store data layer)
5. Persona assembly (deterministic projection; empty persona is legal)

Does not depend on a KiraAI process; LLM encoding/vector retrieval are out of scope for this script (they need a host model config).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = "/data/KiraAI/data/config/plugins/kira-ai-plugin-noriflow-memory.json"

# Make plugin modules importable directly from this script
# (package context)
sys.path.insert(0, str(PLUGIN_DIR.parent))


def _load_config() -> dict:
    path = os.environ.get("NORIFLOW_MEMORY_CONFIG", DEFAULT_CONFIG)
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


async def main() -> int:
    results: list[tuple[str, bool, str]] = []

    # 1. Config
    try:
        cfg = _load_config()
        dsn = str(cfg.get("dsn", "") or "").strip()
        assert dsn, "dsn 未配置"
        results.append(("配置加载", True, f"dsn={dsn.split('@')[-1]}"))
    except Exception as exc:
        results.append(("配置加载", False, str(exc)))
        _report(results)
        return 1

    # Dynamically load plugin modules (package context)
    pkg_name = "noriflow_memory_live_pkg"
    import types

    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PLUGIN_DIR)]
    sys.modules[pkg_name] = pkg
    import importlib.util

    def load(name: str):
        spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.{name}", PLUGIN_DIR / f"{name}.py"
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{pkg_name}.{name}"] = mod
        spec.loader.exec_module(mod)
        return mod

    try:
        config_mod = load("config")
        db_mod = load("db")
        envelope_mod = load("envelope")
        webui_store = load("webui_store")
        config_cls = config_mod.LocalMemoryConfig
        results.append(("模块加载", True, "config/db/envelope/webui_store"))
    except Exception as exc:
        results.append(("模块加载", False, f"{exc}（缺依赖？asyncpg/json_repair）"))
        _report(results)
        return 1

    config = config_cls(
        **{
            k: v
            for k, v in cfg.items()
            if k in config_cls.model_fields and k != "enabled"
        }
    )
    db = db_mod.MemoryDatabase(config)

    # 2. Connect + migrate (idempotent: run twice)
    try:
        await db.connect()
        migrations = PLUGIN_DIR / "migrations"
        await db.apply_migrations(migrations)
        await db.apply_migrations(migrations)
        results.append(("连接与迁移", True, "迁移可重复执行"))
    except Exception as exc:
        results.append(("连接与迁移", False, str(exc)))
        _report(results)
        return 1

    # 3. Summary write + cleanup
    try:
        probe = f"livecheck-{int(time.time())}"
        content = f'<msg ts="2026-01-01 00:00:00" uid="u-live" name="tester">回环测试 {probe}</msg>'
        document_id = f"livecheck-{hashlib.md5(content.encode()).hexdigest()[:12]}"
        async with db.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO memory_chat_summary
                    (document_id, kind, platform, session_id, group_id, user_id,
                     participants, content, occurred_at)
                VALUES ($1,'chat_summary','livecheck','sess-live','',$1,'{livecheck:u-live}',$2,now())
                ON CONFLICT (document_id) DO NOTHING
                """,
                document_id,
                content,
            )
            row = await conn.fetchval(
                "SELECT count(*) FROM memory_chat_summary WHERE document_id = $1",
                document_id,
            )
        ok = row == 1
        results.append(("摘要写入", ok, f"document_id={document_id} rows={row}"))
    except Exception as exc:
        document_id = ""
        results.append(("摘要写入", False, str(exc)))

    try:
        async with db.pool.acquire() as conn:
            deleted = await conn.fetchval(
                "DELETE FROM memory_chat_summary WHERE document_id = $1 RETURNING id",
                document_id,
            )
        results.append(("摘要清理", deleted is not None, f"deleted={document_id}"))
    except Exception as exc:
        results.append(("摘要清理", False, str(exc)))

    # 4. Maintenance data-layer queries
    try:
        overview = await webui_store.fetch_overview(db.pool)
        results.append(
            (
                "维护查询-概览",
                "summaries" in overview,
                f"summaries={overview.get('summaries')} clusters={overview.get('clusters')}",
            )
        )
    except Exception as exc:
        results.append(("维护查询-概览", False, str(exc)))

    try:
        facts = await webui_store.fetch_facts(db.pool, 1, 5)
        summaries = await webui_store.fetch_summaries(db.pool, 1, 5)
        clusters = await webui_store.fetch_clusters(db.pool, 1, 5)
        ok = all("items" in d for d in (facts, summaries, clusters))
        results.append(("维护查询-列表", ok, "facts/summaries/clusters 分页查询正常"))
    except Exception as exc:
        results.append(("维护查询-列表", False, str(exc)))

    # 5. Profile assembly (empty text is expected with no data)
    try:
        persona_mod = load("persona_service")
        svc = persona_mod.LocalPersonaService(
            db=db, config=config, bot_nickname="tester"
        )
        text = await svc.build_profile_text(
            user_id="u-nonexist-livecheck", platform="livecheck"
        )
        results.append(("画像拼装", text == "", f"无数据画像为空串（len={len(text)}）"))
    except Exception as exc:
        results.append(("画像拼装", False, str(exc)))

    # Cleanup: close the connection pool
    with contextlib.suppress(Exception):
        await db.close()

    # Envelope format smoke check (no DB dependency)
    line = envelope_mod.format_history_message(
        speaker_name="t",
        content="hello",
        user_id="u1",
        nickname="t",
        cardname="c",
    )
    results.append(("信封格式", 'uid="u1"' in line, line[:60]))

    ok = _report(results)
    return 0 if ok else 1


def _report(results) -> bool:
    ok = all(r[1] for r in results)
    for name, passed, detail in results:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    print(f"\n{sum(1 for r in results if r[1])}/{len(results)} checks passed")
    return ok


if __name__ == "__main__":
    t0 = time.time()
    code = asyncio.run(main())
    print(f"(耗时 {time.time() - t0:.1f}s)")
    sys.exit(code)
