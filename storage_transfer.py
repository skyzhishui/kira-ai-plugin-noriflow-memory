"""Memory transfer jobs, maintenance gate and live cutover."""

from __future__ import annotations

import asyncio
import json
import secrets
import sqlite3
import time
from collections import deque
from contextlib import asynccontextmanager
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import asyncpg
from fastapi import HTTPException

from core.plugin import logger

from . import config_web
from .db import create_backend
from .storage_copy import TransferError, check_schema, copy_database, counts
from .storage_targets import (
    SQLitePublication,
    pg_check,
    pg_preflight,
    sqlite_check,
    sqlite_path,
)

ROOT = Path(__file__).parent


def guarded(func):
    """Fence foreground work during snapshot and cutover, including old calls."""

    @wraps(func)
    async def call(self, *args, **kwargs):
        jobs = getattr(self, "_transfer", None)
        if jobs is None:
            return await func(self, *args, **kwargs)
        if jobs.paused:
            if func.__name__.startswith("api_"):
                raise HTTPException(
                    status_code=409, detail="记忆库正在迁移，请稍后再试。"
                )
            if func.__name__ == "inject_memory":
                return None
            return "记忆库正在迁移，请稍后再试。"
        jobs.active += 1
        try:
            return await func(self, *args, **kwargs)
        finally:
            jobs.active -= 1

    return call


def safe_error(exc):
    if isinstance(exc, TransferError):
        return str(exc)
    if isinstance(exc, asyncpg.InvalidAuthorizationSpecificationError):
        return "PostgreSQL 身份验证失败，请核对账号和密码。"
    if isinstance(exc, asyncpg.InsufficientPrivilegeError):
        return "PostgreSQL 权限不足，请检查建库、建表权限并请管理员启用 vector 扩展。"
    if isinstance(exc, asyncpg.PostgresError):
        return (
            f"PostgreSQL 操作失败（SQLSTATE {exc.sqlstate}），请检查目标库及 pgvector。"
        )
    if isinstance(exc, sqlite3.Error):
        return "SQLite 文件损坏、被占用或无法读写，请关闭其他连接并检查文件。"
    if isinstance(exc, (OSError, asyncio.TimeoutError)):
        return "连接或文件操作失败，请检查网络、目录权限、磁盘空间及数据库占用。"
    if isinstance(exc, (ValueError, TypeError, OverflowError)):
        return "连接参数或源数据格式不兼容，请检查连接串、时间和向量。"
    return "迁移失败，请检查数据库环境与插件状态。"


class StorageTransfer:
    def __init__(self, plugin):
        self.plugin = plugin
        self.active = 0
        self.paused = False
        self.events = deque()
        self.task = None
        self.plan = None
        self.checking = False
        self.closed = False
        self.status = {"running": False}
        self.history = deque(maxlen=10)

    def info(self):
        p = self.plugin
        cfg = p.ctx.plugin_mgr.get_plugin_config(p._plugin_id()) or {}
        return {
            "backend": getattr(p, "_backend_name", None),
            "ready": p._ready,
            "sqlite": str(
                sqlite_path(p._plugin_data_dir(), cfg.get("sqlite_path"), "")
            ),
            "saved_dsn": bool(cfg.get("dsn")),
            "job": dict(self.status),
            "history": list(self.history),
        }

    def available(self):
        if (
            self.closed
            or not self.plugin._ready
            or self.checking
            or self.status["running"]
        ):
            raise HTTPException(
                status_code=409, detail="记忆服务未就绪或正在执行迁移检查及任务。"
            )

    async def preview(self, body):
        self.available()
        self.checking = True
        self.plan = None
        p = self.plugin
        try:
            saved = dict(p.ctx.plugin_mgr.get_plugin_config(p._plugin_id()) or {})
            if body.get("source", p._backend_name) != p._backend_name:
                raise TransferError("正在使用的数据库已变化，请重新打开设置页。")
            pg = p._backend_name == "sqlite"
            admin_dsn = ""
            if (
                p._config.embedding_dims != 1024
                or int(saved.get("embedding_dims", 1024)) != 1024
            ):
                raise TransferError("PostgreSQL 要求配置与实际向量均为 1024 维。")
            stamp = None
            create = body.get("create") is True
            if pg:
                dsn = (body.get("dsn") or saved.get("dsn") or "").strip()
                if not dsn:
                    raise TransferError("请填写目标 PostgreSQL 连接串。")
                changes = {"storage_backend": "postgres", "dsn": dsn}
                admin_dsn = (body.get("admin_dsn") or "").strip()
                target = await pg_check(dsn, create, admin_dsn=admin_dsn)
            else:
                path = sqlite_path(
                    p._plugin_data_dir(),
                    saved.get("sqlite_path"),
                    (body.get("filename") or "").strip(),
                )
                changes = {"storage_backend": "sqlite", "sqlite_path": str(path)}
                target, stamp = await asyncio.to_thread(sqlite_check, path)
            if body.get("test") is True:
                return {"target": target}
            async with p._db.pool.acquire() as conn:
                await check_schema(conn, not pg)
                sizes = await counts(conn, not pg)
            token = secrets.token_urlsafe(24)
            self.plan = (
                token,
                time.monotonic() + 300,
                changes,
                target,
                stamp,
                saved,
                body.get("switch") is True,
                admin_dsn,
            )
            asyncio.get_running_loop().call_later(300, self.expire, token)
            return {"token": token, "counts": sizes, "target": target}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=safe_error(exc)) from None
        finally:
            self.checking = False

    def expire(self, token):
        if self.plan and self.plan[0] == token:
            self.plan = None

    def start(self, body):
        self.available()
        if (
            not self.plan
            or body.get("token") != self.plan[0]
            or time.monotonic() >= self.plan[1]
            or body.get("confirm") is not True
        ):
            raise HTTPException(
                status_code=409, detail="预览已过期或未确认，请重新扫描。"
            )
        plan, self.plan = self.plan, None
        self.status = {
            "running": True,
            "stage": "准备目标库",
            "started": int(time.time()),
            "destination": plan[2]["storage_backend"],
            "switched": False,
            "copied": 0,
        }
        self.task = asyncio.create_task(
            self.run(*plan[2:]), name="noriflow-storage-transfer"
        )
        return dict(self.status)

    async def close(self):
        self.closed = True
        self.plan = None
        if self.task:
            await asyncio.shield(self.task)

    async def persist_pending(self, sid):
        """Require the exact pending snapshot, even if the guarded upsert skipped it."""
        p = self.plugin
        await p._save_retain_pending(sid)
        state = p._pending_snapshot_for_row(sid)
        if state is None:
            return
        async with p._db.pool.acquire() as conn:
            raw = await conn.fetchval(
                "SELECT payload FROM memory_retain_pending WHERE session_key=$1", sid
            )
        if not raw or json.loads(raw) != p._retain_payload(state):
            raise TransferError("待整理对话未能完整写入数据库。")

    async def replay(self):
        p = self.plugin
        self.status.update(stage="保存暂存对话", table="")
        pending = set()
        failed = set()
        while self.events:
            touched = set()
            while self.events:
                args = self.events.popleft()
                if len(args) != 1:
                    p._append_history(*args, replay=True)
                    continue
                sid = args[0]
                try:
                    await p._on_session_memory_updated_impl(
                        SimpleNamespace(payload={"session": sid}), snapshot_only=True
                    )
                    if sid in p._retain_pending:
                        touched.add(sid)
                except Exception:
                    failed.add(sid)
            for sid in touched:
                try:
                    await self.persist_pending(sid)
                    pending.add(sid)
                except Exception:
                    failed.add(sid)
                    p._spawn_pending_save(sid)
        if failed:
            self.status["warning"] = (
                "部分暂存对话尚未确认落盘，请保持服务运行并检查数据库。"
            )
        for sid in pending - failed:
            state = p._retain_pending.get(sid)
            if state and getattr(state, "_retain_rounds", 1) >= p._retain_interval_for(
                sid.split(":", 2)[1]
            ):
                p._flush_pending_batch(sid)

    @asynccontextmanager
    async def maintenance(self):
        p = self.plugin
        self.status.update(stage="等待在途写入完成")
        self.paused = True
        agents = [
            x for x in (p._merge_agent, p._backfill_task) if x is not None and x.running
        ]
        sweep = p._retain_sweep_task
        try:
            deadline = time.monotonic() + 90
            while self.active or p._retain_handler_active:
                if time.monotonic() > deadline:
                    raise TransferError("仍有未完成的记忆请求，请稍后重试。")
                await asyncio.sleep(0.05)
            if p._relation_controller and p._relation_controller.state.get("running"):
                raise TransferError("关系回填运行中，请等待结束后再迁移。")
            if sweep:
                sweep.cancel()
                await asyncio.gather(sweep, return_exceptions=True)
                p._retain_sweep_task = None
            for agent in agents:
                await agent.stop()
            # Reinforcement tasks outlive the request that scheduled them.
            while tasks := (p._retain_tasks | p._memory_kernel._reinforce_tasks):
                _, pending = await asyncio.wait(
                    tasks, timeout=max(0, deadline - time.monotonic())
                )
                if pending:
                    raise TransferError("记忆整理或召回写入尚未结束，请稍后重试。")
                await asyncio.sleep(0)
            for sid in list(p._retain_pending):
                await self.persist_pending(sid)
            yield
        finally:
            try:
                await self.replay()
            finally:
                self.status.update(stage="恢复记忆服务", table="")
                self.paused = False
                for agent in agents:
                    agent.start()
                if sweep and p._retain_sweep_task is None:
                    p._retain_sweep_task = asyncio.create_task(p._retain_sweep_loop())

    def check_saved(self, saved):
        p = self.plugin
        if (
            self.closed
            or dict(p.ctx.plugin_mgr.get_plugin_config(p._plugin_id()) or {}) != saved
        ):
            raise TransferError("服务正在停止或配置已变化，请重新扫描。")

    async def activate(self, target, changes, saved):
        from core.plugin.manager import PLUGIN_CONFIG_DIR

        p = self.plugin
        pid = p._plugin_id()
        pm = p.ctx.plugin_mgr
        if not isinstance(getattr(pm, "plugin_configs", None), dict):
            raise TransferError("宿主插件配置不可写。")
        self.check_saved(saved)
        # No await between committing the settings and rebinding services.
        config_web.persist_host_config(PLUGIN_CONFIG_DIR, pid, changes, saved)
        pm.plugin_configs[pid] = p.plugin_cfg = {**saved, **changes}
        for key, value in changes.items():
            setattr(p._config, key, value)
        old = p._db
        p._backend_name = target.dialect
        p._db = p._memory_kernel.db = target
        for service in (
            p._memory_kernel.alias_store,
            p._persona_service,
            p._merge_agent,
            p._backfill_task,
        ):
            if service is not None:
                service._db = target
        self.status["switched"] = True
        try:
            await old.close()
        except Exception:
            self.status["warning"] = "已切换，但原连接池关闭异常。"

    async def run(self, changes, preview, stamp, saved, switch, admin_dsn):
        p = self.plugin
        publication = target = None
        success = False
        try:
            self.check_saved(saved)
            pg = changes["storage_backend"] == "postgres"
            async with p._db.pool.acquire() as conn:
                await check_schema(conn, not pg)
            cfg = p._config.model_copy(update=changes)
            if pg:
                await pg_check(
                    cfg.dsn, preview["create"], execute=True, admin_dsn=admin_dsn
                )
                admin_dsn = ""
            else:
                path = Path(cfg.sqlite_path)
                _, current = await asyncio.to_thread(sqlite_check, path)
                if current != stamp:
                    raise TransferError("目标库在预览后有变化，请重新扫描。")
                publication = SQLitePublication(
                    path, stamp, preview["backup"], expected=preview["counts"]
                )
                cfg.sqlite_path = str(await asyncio.to_thread(publication.stage))
            target = create_backend(cfg)
            await target.connect()
            if pg:
                await target.apply_migrations(
                    ROOT / "migrations", preflight=pg_preflight
                )
            else:
                await target.apply_migrations(ROOT / "migrations_sqlite")
            async with self.maintenance():
                self.check_saved(saved)
                await copy_database(p._db, target, self.status)
                if publication:
                    self.status.update(stage="备份并安装新库")
                    await target.close()
                    await asyncio.to_thread(publication.publish)
                    if publication.keep:
                        self.status["backup"] = str(publication.old)
                    if switch:
                        cfg.sqlite_path = str(publication.path)
                        target = create_backend(cfg)
                        await target.connect()
                else:
                    self.status["pg_copied"] = True
                if switch:
                    await self.activate(target, changes, saved)
                success = True
        except Exception as exc:
            self.status["error"] = safe_error(exc)
            logger.warning(
                "记忆库迁移未完成（%s）：%s", type(exc).__name__, self.status["error"]
            )
        finally:
            try:
                if target and not self.status["switched"]:
                    await target.close()
                if publication:
                    await asyncio.to_thread(
                        publication.finish, success or self.status["switched"]
                    )
                    if not success and not self.status["switched"]:
                        self.status.pop("backup", None)
            except Exception:
                self.status["warning"] = (
                    "文件或连接清理失败，请核对目标和备份后再操作。"
                )
                if publication and publication.old:
                    self.status["backup"] = str(publication.old)
            self.status.update(
                running=False,
                stage=("完成（有警告）" if self.status.get("warning") else "完成")
                if success
                else "未完成",
                finished=int(time.time()),
            )
            self.history.appendleft(dict(self.status))
