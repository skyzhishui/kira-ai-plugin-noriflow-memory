"""Self-contained SQLite tests and opt-in disposable PostgreSQL integration."""

import asyncio
import json
import os
import secrets
import shutil
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from plugin_env import load_modules
from test_noriflow_memory import FakeCtx, FakeSession, make_msg

main, targets, jobs, copier = load_modules(
    "main", "storage_targets", "storage_transfer", "storage_copy"
)


@contextmanager
def postgres(root):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    secret = secrets.token_hex(16)
    password = root / "pw"
    password.write_text(secret + "\n")
    data = root / "pg"
    subprocess.run(
        [
            "initdb",
            "-D",
            str(data),
            "-U",
            "test_admin",
            "--pwfile",
            str(password),
            "-A",
            "scram-sha-256",
            "-E",
            "UTF8",
            "--no-locale",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    ctl = ["pg_ctl", "-D", str(data), "-w"]
    subprocess.run(
        [
            *ctl,
            "-l",
            str(root / "server.log"),
            "-o",
            f"-h 127.0.0.1 -k '' -p {port}",
            "start",
        ],
        env={**os.environ, "LC_ALL": "C"},
        check=True,
    )
    try:
        yield f"postgresql://test_admin:{secret}@127.0.0.1:{port}/mem-test"
    finally:
        subprocess.run([*ctl, "-m", "fast", "stop"], check=True)


def make_db(path, value):
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            "CREATE TABLE _memory_local_migrations(version INTEGER); CREATE TABLE memory_chat_summary(id INTEGER);"
        )
        conn.execute("INSERT INTO memory_chat_summary VALUES(?)", (value,))
        conn.commit()


class PublicationTests(unittest.TestCase):
    def test_restore_and_collision(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "memory.sqlite3"
            make_db(path, 42)
            for success in (False, True, True):
                meta, stamp = targets.sqlite_check(path)
                self.assertTrue(meta["backup"])
                pub = targets.SQLitePublication(path, stamp, True)
                make_db(pub.stage(), 99)
                pub.publish()
                pub.finish(success)
                with closing(sqlite3.connect(path)) as conn:
                    self.assertEqual(
                        conn.execute("SELECT id FROM memory_chat_summary").fetchone()[
                            0
                        ],
                        99 if success else 42,
                    )
            self.assertEqual(len(list(path.parent.glob("*.bak_*"))), 2)

    def test_busy_and_stale(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.db"
            make_db(path, 1)
            with closing(sqlite3.connect(path)) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("INSERT INTO memory_chat_summary VALUES (2)")
                conn.commit()
                meta, stamp = targets.sqlite_check(path)
                self.assertEqual(meta["counts"][copier.SUMMARY], 2)
                conn.execute("BEGIN IMMEDIATE")
                pub = targets.SQLitePublication(path, stamp, True)
                make_db(pub.stage(), 4)
                with self.assertRaises((targets.TransferError, sqlite3.Error)):
                    pub.publish()
                pub.finish(False)
                conn.rollback()
            _, stamp = targets.sqlite_check(path)
            pub = targets.SQLitePublication(path, stamp, True)
            make_db(pub.stage(), 4)
            with closing(sqlite3.connect(path)) as conn:
                conn.execute("INSERT INTO memory_chat_summary VALUES (3)")
                conn.commit()
            with self.assertRaises(targets.TransferError):
                pub.publish()
            pub.finish(False)
            self.assertFalse(list(path.parent.glob("*.bak_*")))

    def test_late_write_to_previously_empty_target(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "live.db"
            make_db(path, 1)
            with closing(sqlite3.connect(path)) as c:
                c.execute("DELETE FROM memory_chat_summary")
                c.commit()
            meta, stamp = targets.sqlite_check(path)
            pub = targets.SQLitePublication(path, stamp, False, expected=meta["counts"])
            make_db(pub.stage(), 42)
            seal = targets._seal

            def insert_before_lock(file, **kwargs):
                if file == path:
                    with closing(sqlite3.connect(path)) as c:
                        c.execute("INSERT INTO memory_chat_summary VALUES(98)")
                        c.commit()
                return seal(file, **kwargs)

            with (
                patch.object(targets, "_seal", insert_before_lock),
                self.assertRaises(targets.TransferError),
            ):
                pub.publish()
            pub.finish(False)
            with closing(sqlite3.connect(path)) as c:
                self.assertEqual(
                    c.execute("SELECT id FROM memory_chat_summary").fetchone(), (98,)
                )

    def test_same_count_update_before_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "live.db"
            make_db(path, 1)
            meta, stamp = targets.sqlite_check(path)
            pub = targets.SQLitePublication(path, stamp, True, expected=meta["counts"])
            make_db(pub.stage(), 42)
            seal = targets._seal

            def update_before_lock(file, **kwargs):
                if file == path:
                    with closing(sqlite3.connect(path)) as conn:
                        conn.execute("UPDATE memory_chat_summary SET id=9")
                        conn.commit()
                return seal(file, **kwargs)

            try:
                with (
                    patch.object(targets, "_seal", update_before_lock),
                    self.assertRaises(targets.TransferError),
                ):
                    pub.publish()
            finally:
                pub.finish(False)
            with closing(sqlite3.connect(path)) as conn:
                self.assertEqual(
                    conn.execute("SELECT id FROM memory_chat_summary").fetchall(),
                    [(9,)],
                )
            self.assertFalse(list(path.parent.glob("*.bak_*")))

    def test_commit_after_last_stat_before_exclusive(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "live.db"
            make_db(path, 1)
            meta, stamp = targets.sqlite_check(path)
            pub = targets.SQLitePublication(path, stamp, True, expected=meta["counts"])
            make_db(pub.stage(), 42)
            connect = sqlite3.connect
            injected = []

            class RacingConnection(sqlite3.Connection):
                def execute(self, sql, *args, **kwargs):
                    if sql == "BEGIN EXCLUSIVE":
                        with closing(connect(path, timeout=0)) as writer:
                            writer.execute("UPDATE memory_chat_summary SET id=8")
                            writer.commit()
                            injected.append(True)
                    return super().execute(sql, *args, **kwargs)

            def open_database(database, **kwargs):
                if database == path.as_uri() + "?mode=rw":
                    kwargs["factory"] = RacingConnection
                return connect(database, **kwargs)

            try:
                with (
                    patch.object(targets.sqlite3, "connect", open_database),
                    self.assertRaisesRegex(targets.TransferError, "数据已变化"),
                ):
                    pub.publish()
            finally:
                pub.finish(False)
            self.assertEqual(injected, [True])
            with closing(connect(path)) as conn:
                self.assertEqual(
                    conn.execute("SELECT id FROM memory_chat_summary").fetchall(),
                    [(8,)],
                )

    def test_exclusive_through_backup_replace_and_rollback(self):
        writer = """
import os, sqlite3, sys
from contextlib import closing
try:
    with closing(sqlite3.connect(sys.argv[1], timeout=0)) as conn:
        conn.execute('INSERT INTO memory_chat_summary VALUES (9)')
        conn.commit()
except sqlite3.OperationalError as exc:
    expected = 'unable to open database file' if os.name == 'nt' else 'locked'
    if expected not in str(exc):
        raise
    print('locked')
else:
    print('written')
"""
        for mode in ("DELETE", "WAL"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "live.db"
                make_db(path, 1)
                with closing(sqlite3.connect(path)) as conn:
                    conn.execute(f"PRAGMA journal_mode={mode}")
                meta, stamp = targets.sqlite_check(path)
                pub = targets.SQLitePublication(
                    path, stamp, True, expected=meta["counts"]
                )
                make_db(pub.stage(), 42)
                link, replace = os.link, targets._replace
                results = []

                def probe(path=path, results=results):
                    results.append(
                        subprocess.check_output(
                            [sys.executable, "-c", writer, str(path)],
                            text=True,
                            timeout=10,
                        ).strip()
                    )

                def backup(src, dst, link=link, probe=probe):
                    probe()
                    link(src, dst)

                def swap(src, dst, replace=replace, probe=probe):
                    probe()
                    replace(src, dst)

                with (
                    patch.object(targets.os, "link", backup),
                    patch.object(targets, "_replace", swap),
                ):
                    pub.publish()
                    pub.finish(False)
                self.assertEqual(results, ["locked"] * 3)
                with closing(sqlite3.connect(path, timeout=0)) as conn:
                    self.assertEqual(
                        conn.execute("SELECT id FROM memory_chat_summary").fetchall(),
                        [(1,)],
                    )
                    conn.execute("INSERT INTO memory_chat_summary VALUES (7)")
                    conn.commit()

    @unittest.skipUnless(os.name == "nt", "Windows handle handoff")
    def test_windows_rejects_commit_during_lock_handoff(self):
        windows = load_modules("storage_windows")[0]
        guard = windows.guard
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "记忆 库.db"
            make_db(path, 1)
            meta, stamp = targets.sqlite_check(path)
            pub = targets.SQLitePublication(path, stamp, True, expected=meta["counts"])
            make_db(pub.stage(), 42)

            @contextmanager
            def race(file):
                before = file.stat()
                with closing(sqlite3.connect(file, timeout=0)) as writer:
                    writer.execute("UPDATE memory_chat_summary SET id=8")
                    writer.commit()
                # Same file, size and timestamps: require the change counter too.
                os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
                with guard(file) as header:
                    yield header

            with (
                patch.object(windows, "guard", race),
                self.assertRaises(targets.TransferError),
            ):
                pub.publish()
            pub.finish(False)
            self.assertEqual(list(path.parent.iterdir()), [path])
            with closing(sqlite3.connect(path)) as conn:
                self.assertEqual(
                    conn.execute("SELECT id FROM memory_chat_summary").fetchall(),
                    [(8,)],
                )

    @unittest.skipUnless(os.name == "nt", "Windows handle handoff")
    def test_windows_open_handle_blocks_publication_then_allows_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "记忆 库.db"
            make_db(path, 1)
            meta, stamp = targets.sqlite_check(path)
            pub = targets.SQLitePublication(path, stamp, True, expected=meta["counts"])
            make_db(pub.stage(), 42)
            with closing(sqlite3.connect(path)) as reader:
                with self.assertRaises((OSError, targets.TransferError, sqlite3.Error)):
                    pub.publish()
                self.assertEqual(
                    reader.execute("SELECT id FROM memory_chat_summary").fetchall(),
                    [(1,)],
                )
            self.assertFalse(list(path.parent.glob("*.bak_*")))
            pub.publish()
            pub.finish(True)
            with closing(sqlite3.connect(path)) as conn:
                self.assertEqual(
                    conn.execute("SELECT id FROM memory_chat_summary").fetchall(),
                    [(42,)],
                )
            with closing(sqlite3.connect(pub.old)) as conn:
                self.assertEqual(
                    conn.execute("SELECT id FROM memory_chat_summary").fetchall(),
                    [(1,)],
                )

    def test_rollback_replace_failure_keeps_backup_and_flags_live_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "live.db"
            make_db(path, 1)
            meta, stamp = targets.sqlite_check(path)
            pub = targets.SQLitePublication(path, stamp, True, expected=meta["counts"])
            make_db(pub.stage(), 42)
            pub.publish()
            with (
                patch.object(
                    targets, "_replace", side_effect=PermissionError("denied")
                ),
                self.assertRaises(targets.RollbackReplaceError) as caught,
            ):
                pub.finish(False)
            self.assertIn("目标路径仍为未采用的新库", str(caught.exception))
            self.assertIn("原库保留在备份路径", str(caught.exception))
            self.assertTrue(pub.old.exists())
            with closing(sqlite3.connect(path)) as conn:
                self.assertEqual(
                    conn.execute("SELECT id FROM memory_chat_summary").fetchall(),
                    [(42,)],
                )
            with closing(sqlite3.connect(pub.old)) as conn:
                self.assertEqual(
                    conn.execute("SELECT id FROM memory_chat_summary").fetchall(),
                    [(1,)],
                )

    def test_cleanup_warning_distinguishes_rollback_failure(self):
        rollback = targets.RollbackReplaceError("目标仍为新库，原库保留在备份路径。")
        self.assertEqual(jobs._cleanup_warning(rollback), str(rollback))
        self.assertIn("清理失败", jobs._cleanup_warning(PermissionError("denied")))
        self.assertNotIn("新库", jobs._cleanup_warning(PermissionError("denied")))

    def test_new_database_rollback_removes_published_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "new.db"
            _, stamp = targets.sqlite_check(path)
            pub = targets.SQLitePublication(path, stamp, False)
            make_db(pub.stage(), 42)
            pub.publish()
            self.assertTrue(path.exists())
            pub.finish(False)
            self.assertEqual(list(path.parent.iterdir()), [])

    def test_empty_backup_and_atomic_publish_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "live.db"
            path.touch()
            for fail in (True, False):
                meta, stamp = targets.sqlite_check(path)
                pub = targets.SQLitePublication(
                    path, stamp, False, expected=meta["counts"]
                )
                make_db(pub.stage(), 42)
                if fail:
                    with (
                        patch.object(targets, "_replace", side_effect=OSError()),
                        self.assertRaises(OSError),
                    ):
                        pub.publish()
                    pub.finish(False)
                    self.assertTrue(path.exists())
                    self.assertFalse(list(path.parent.glob("*.bak_*")))
                else:
                    pub.publish()
                    pub.finish(True)
                    self.assertEqual(pub.old.read_bytes(), b"")
                    self.assertEqual(
                        targets.sqlite_check(pub.old)[0]["counts"][copier.SUMMARY], 0
                    )

    def test_pg_address_with_and_without_options(self):
        base = "postgresql://user@server/database"
        for suffix in ("", "?sslmode=require"):
            self.assertEqual(targets.pg_address(base + suffix), "database")
        with self.assertRaises(targets.TransferError):
            targets.pg_address(base + "?sslmode=")
        with self.assertRaises(ValueError):
            targets.pg_address(base + "?sslmode")

    def test_invalid_target(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.sqlite3"
            path.write_bytes(b"bad database")
            with self.assertRaises((sqlite3.Error, targets.TransferError)):
                targets.sqlite_check(path)
            self.assertEqual(path.read_bytes(), b"bad database")
            with self.assertRaises(targets.TransferError):
                targets.sqlite_path(path.parent, None, "../test.db")
            for name in (
                "a:b.db",
                "a\nb.db",
                "\tname.db",
                "x\x7f.sqlite",
                "\x00test.db",
            ):
                with self.subTest(name=name), self.assertRaises(targets.TransferError):
                    targets.sqlite_path(path.parent, None, name)
            with self.assertRaises(targets.TransferError):
                targets.pg_address(
                    "postgresql://user@server/database?passfile=/example"
                )


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = FakeCtx(fast_llm=False, embedding=False, rerank=False)
        ctx.get_plugin_data_dir = lambda: Path(tmp.name)
        p = self.p = main.NoriflowMemoryPlugin(ctx, {"storage_backend": "sqlite"})
        ctx.plugin_mgr.get_plugin_config = lambda key: p.plugin_cfg
        await p.initialize()
        self.addAsyncCleanup(p.terminate)
        self.jobs = p._transfer

    async def test_replay_invalid_sessions_and_retry(self):
        sid = "qq:dm:42"
        invalid = ["test", "qq:dm", "qq::42", "qq:system:42"]
        plugin = Mock(_retain_pending=dict.fromkeys([*invalid, sid], object()))
        plugin._on_session_memory_updated_impl = AsyncMock()
        plugin._retain_interval_for.return_value = 1
        transfer = jobs.StorageTransfer(plugin)
        transfer.events.extend((s,) for s in [*invalid, sid])

        async def persist(key):
            self.assertEqual(key, sid)
            if transfer.persist_pending.await_count == 1:
                transfer.events.append((sid,))
                raise OSError()

        transfer.persist_pending = AsyncMock(side_effect=persist)
        await transfer.replay()
        self.assertEqual(transfer.persist_pending.await_count, 2)
        plugin._flush_pending_batch.assert_called_once_with(sid)
        self.assertNotIn("warning", transfer.status)

    async def test_failed_resume_is_not_success(self):
        transfer = self.jobs
        target = AsyncMock()
        target.dialect = "postgres"
        with (
            patch.object(jobs, "pg_check", return_value={"create": False}),
            patch.object(jobs, "create_backend", return_value=target),
            patch.object(jobs, "copy_database", new_callable=AsyncMock),
            patch.object(transfer, "replay", side_effect=RuntimeError()),
        ):
            scan = await transfer.preview({"dsn": "postgresql://user@host/db"})
            transfer.start({"confirm": True, "token": scan["token"]})
            await transfer.task
        self.assertEqual(transfer.status["stage"], "未完成")
        self.assertIn("error", transfer.history[0])
        self.assertFalse(transfer.paused)
        self.assertIsNone(transfer.task)

    async def test_status_guard(self):
        self.jobs.paused = True
        with self.assertRaises(main.HTTPException) as error:
            await self.p.api_encode_backfill_status()
        self.assertEqual(error.exception.status_code, 409)

    async def test_close_drains_preview_and_invalidates_plan(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def check(*args, **kwargs):
            started.set()
            await release.wait()
            return {"create": False}

        with patch.object(jobs, "pg_check", check):
            preview = asyncio.create_task(
                self.jobs.preview({"dsn": "postgresql://user@host/db"})
            )
            await asyncio.wait_for(started.wait(), 1)
            close = asyncio.create_task(self.jobs.close())
            await asyncio.sleep(0)
            release.set()
            self.assertFalse(close.done())
            await close
            await asyncio.gather(preview, return_exceptions=True)
        self.assertFalse(self.jobs.checking)
        self.assertIsNone(self.jobs.plan)

    async def test_cancel_before_start_does_not_break_terminate(self):
        with patch.object(jobs, "pg_check", return_value={"create": False}):
            scan = await self.jobs.preview({"dsn": "postgresql://user@host/db"})
            self.jobs.start({"confirm": True, "token": scan["token"]})
            self.jobs.task.cancel()
            await self.p.terminate()
        self.assertFalse(self.p._ready)
        self.assertFalse(self.jobs.status["running"])
        self.assertEqual(self.jobs.history[0]["stage"], "未完成")
        self.assertIsNone(self.jobs.task)

    async def test_shutdown_cancels_slow_copy_and_drains_rollback(self):
        started, rolled_back = asyncio.Event(), asyncio.Event()

        async def slow_copy(*args):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                rolled_back.set()

        target = AsyncMock()
        with (
            patch.object(jobs, "pg_check", return_value={"create": False}),
            patch.object(jobs, "create_backend", return_value=target),
            patch.object(jobs, "copy_database", slow_copy),
            patch.object(jobs, "CLOSE_GRACE", 0.01),
        ):
            scan = await self.jobs.preview({"dsn": "postgresql://user@host/db"})
            self.jobs.start({"confirm": True, "token": scan["token"]})
            await asyncio.wait_for(started.wait(), 1)
            await asyncio.wait_for(self.jobs.close(), 1)
        self.assertTrue(rolled_back.is_set())
        self.assertFalse(self.jobs.paused)
        self.assertIsNone(self.jobs.task)
        self.assertEqual(self.jobs.status["stage"], "未完成")
        target.close.assert_awaited_once()

    async def test_failed_task_does_not_break_terminate(self):
        async def fail():
            raise RuntimeError()

        self.jobs.task = asyncio.create_task(fail())
        await asyncio.sleep(0)
        await self.p.terminate()
        self.assertFalse(self.p._ready)


@unittest.skipUnless(
    os.environ.get("NORIFLOW_TEST_PG") == "1" and shutil.which("initdb"),
    "requires disposable PostgreSQL with pgvector",
)
class LiveTests(unittest.IsolatedAsyncioTestCase):
    async def test_unrelated_indexes_survive(self):
        with tempfile.TemporaryDirectory() as temp, postgres(Path(temp)) as dsn:
            await targets.pg_check(dsn, True, execute=True)
            conn = await jobs.asyncpg.connect(dsn)
            db = jobs.create_backend(
                main.LocalMemoryConfig(storage_backend="postgres", dsn=dsn)
            )
            try:
                await conn.execute(
                    "CREATE TABLE unrelated (id int); INSERT INTO unrelated VALUES (42); CREATE INDEX idx_mea_name ON unrelated(id); CREATE INDEX idx_mcs_fts ON unrelated(id)"
                )
                for execute in (False, True):
                    with self.assertRaises(targets.TransferError):
                        await targets.pg_check(dsn, False, execute=execute)
                await db.connect()
                with self.assertRaises(targets.TransferError):
                    await db.apply_migrations(
                        jobs.ROOT / "migrations", preflight=targets.pg_preflight
                    )
                self.assertIsNone(
                    await conn.fetchval(
                        "SELECT to_regclass('_memory_local_migrations')"
                    )
                )
                # Even an ordinary plugin startup must not drop another table's indexes.
                await db.apply_migrations(jobs.ROOT / "migrations")
                self.assertEqual(
                    await conn.fetchval(
                        "SELECT count(*) FROM pg_indexes WHERE tablename='unrelated'"
                    ),
                    2,
                )
                self.assertEqual(await conn.fetchval("SELECT id FROM unrelated"), 42)
                await conn.execute(
                    "ALTER TABLE memory_chat_summary ADD COLUMN future_field text"
                )
                with self.assertRaises(targets.TransferError):
                    await copier.check_schema(conn, True)
            finally:
                await conn.close()
                await db.close()

    async def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with (
                postgres(root) as dsn,
                patch.dict(
                    sys.modules,
                    {"core.plugin.manager": SimpleNamespace(PLUGIN_CONFIG_DIR=root)},
                ),
            ):
                ctx = FakeCtx(fast_llm=False, embedding=False, rerank=False)
                ctx.get_plugin_data_dir = lambda: root
                p = main.NoriflowMemoryPlugin(ctx, {"storage_backend": "sqlite"})
                pm = ctx.plugin_mgr
                pm.plugin_configs = {p._plugin_id(): p.plugin_cfg}
                pm.get_plugin_config = lambda key: pm.plugin_configs[key]
                await p.initialize()
                try:
                    self.assertTrue(p._ready)
                    await self.exercise(p, root, dsn)
                finally:
                    await p.terminate()

    async def exercise(self, p, root, dsn):
        stamp = "2026-12-28T00:00:00.123456Z"
        vector = struct.pack("<1024f", *[0.001 * i for i in range(1024)])
        async with p._db.pool.acquire() as c:
            await c.executemany(
                "INSERT INTO memory_chat_summary(id,document_id,content,occurred_at,archived,archived_at,last_recall_at,recall_count,search_text,embedding,participants) VALUES($1,$2,'test',$3,1,$3,$3,7,'hello',$4,$5)",
                [(i, str(i), stamp, vector, '["qq:1"]') for i in range(1, 132)],
            )
            await c.execute(
                "INSERT INTO memory_persona_fact_raw(id,document_id,user_id,category,statement,confidence,occurred_at) VALUES(1,'d','1','stable','a','high',$1)",
                stamp,
            )
            await c.execute(
                "INSERT INTO memory_fact_cluster(id,user_id,category,canonical_statement,score,occurred_at,replaced_by,source_fact_ids) VALUES(1,'1','stable','a',0.8,$1,2,'[1]'),(2,'1','stable','b',0.9,$1,NULL,'[1]')",
                stamp,
            )
            await c.execute(
                "INSERT INTO memory_user_profile(user_id,category,cluster_id,statement,score) VALUES('1','stable',2,'b',0.9)"
            )
            await c.execute(
                "INSERT INTO memory_entity_alias(user_id,name) VALUES('1','alias')"
            )
            await c.execute(
                "INSERT INTO memory_entity_edge(subject_uid,object_uid,relation_label,statement) VALUES('1','2','friend','a')"
            )
            await c.execute(
                "INSERT INTO memory_retain_pending VALUES('test','{}',$1)", stamp
            )
            await c.execute("INSERT INTO _memory_local_kv(key,value) VALUES('x','y')")
        with self.assertRaises(main.HTTPException):
            await p.api_transfer_preview({"dsn": dsn, "create": False})
        user_password = secrets.token_hex(16)
        admin = await jobs.asyncpg.connect(dsn, database="postgres")
        try:
            await admin.execute(
                f"CREATE ROLE memory_user LOGIN PASSWORD '{user_password}'"
            )
        finally:
            await admin.close()
        daily = f"postgresql://memory_user:{user_password}@" + dsn.split("@", 1)[1]
        with self.assertRaises(main.HTTPException):
            await p.api_transfer_preview({"dsn": daily, "create": True})
        req = {"dsn": daily, "admin_dsn": dsn, "create": True, "switch": True}
        with self.assertRaises(main.HTTPException):
            await p.api_transfer_preview({**req, "source": "postgres"})
        p.plugin_cfg["embedding_dims"] = None
        await p.api_transfer_preview({**req, "test": True})
        p.plugin_cfg["embedding_dims"] = 768
        with self.assertRaises(main.HTTPException):
            await p.api_transfer_preview({**req, "test": True})
        del p.plugin_cfg["embedding_dims"]
        admin = await jobs.asyncpg.connect(dsn, database="postgres")
        try:
            await admin.execute("ALTER ROLE memory_user CREATEDB")
            with self.assertRaisesRegex(targets.TransferError, "vector"):
                await targets.pg_check(daily, True, admin_dsn=daily)
            await admin.execute("ALTER ROLE memory_user NOCREATEDB")
            await admin.execute("REVOKE CONNECT ON DATABASE postgres FROM PUBLIC")
            for execute in (False, True):
                with self.assertRaisesRegex(targets.TransferError, "维护库"):
                    await targets.pg_check(daily, True, execute=execute, admin_dsn=dsn)
            await admin.execute("GRANT CONNECT ON DATABASE postgres TO PUBLIC")
            with self.assertRaises(jobs.asyncpg.InvalidAuthorizationSpecificationError):
                await targets.pg_check(
                    daily.replace(user_password, "invalid"),
                    True,
                    execute=True,
                    admin_dsn=dsn,
                )
            self.assertFalse(
                await admin.fetchval(
                    "SELECT EXISTS(SELECT 1 FROM pg_database WHERE datname='mem-test')"
                )
            )
        finally:
            await admin.close()
        async with p._db.pool.acquire() as c:
            await c.execute(
                "UPDATE memory_chat_summary SET embedding=$1 WHERE id=1", b"bad"
            )
        with self.assertRaises(main.HTTPException):
            await p.api_transfer_preview(req)
        async with p._db.pool.acquire() as c:
            await c.execute(
                "UPDATE memory_chat_summary SET embedding=$1 WHERE id=1", vector
            )
        async with p._db.pool.acquire() as c:
            await c.execute(
                "INSERT INTO _memory_local_migrations(version,name) VALUES(99,'future')"
            )
        with self.assertRaises(main.HTTPException):
            await p.api_transfer_preview(req)
        async with p._db.pool.acquire() as c:
            await c.execute("DELETE FROM _memory_local_migrations WHERE version=99")
            await c.execute(
                "ALTER TABLE memory_chat_summary ADD COLUMN future_field TEXT"
            )
        with self.assertRaises(main.HTTPException):
            await p.api_transfer_preview(req)
        async with p._db.pool.acquire() as c:
            await c.execute("ALTER TABLE memory_chat_summary DROP COLUMN future_field")
        scan = await p.api_transfer_preview(req)
        self.assertTrue(scan["target"]["create"])
        self.assertTrue((await p.api_transfer_preview(req))["target"]["create"])
        with self.assertRaises(main.HTTPException):
            await p.api_transfer_start({"token": scan["token"], "confirm": True})
        # Even a late failure must roll back the entire data transaction.
        with patch.object(
            copier, "_verify_indexes", side_effect=targets.TransferError("模拟校验失败")
        ):
            await self.transfer(p, req, fails=True)
        self.assertEqual(p._backend_name, "sqlite")
        self.assertFalse(any((await targets.pg_check(daily, False))["counts"].values()))
        await self.transfer(p, req)
        self.assertEqual(p._backend_name, "postgres")
        self.assertTrue(p._db.dsn == daily)
        self.assertFalse(dsn in (root / (p._plugin_id() + ".json")).read_text())
        self.assertNotIn(dsn, str(await p.api_transfer_status()))
        with self.assertRaises(targets.TransferError):
            await targets.pg_check(dsn, True)
        async with p._db.pool.acquire() as c:
            self.assertEqual(
                await c.fetchval(
                    "INSERT INTO memory_chat_summary(document_id,content,occurred_at) VALUES('new','more',now()) RETURNING id"
                ),
                132,
            )
        # Confirm the ordinary fresh-install path still removes our own old indexes.
        async with p._db.pool.acquire() as conn:
            for name in ("idx_mcs_fts", "idx_mea_name"):
                self.assertIsNone(
                    await conn.fetchval("SELECT to_regclass($1)::text", name)
                )
            self.assertIsNotNone(
                await conn.fetchval("SELECT to_regclass('idx_mcs_tsv')::text")
            )
        await self.check_cli_preview(root, daily)
        path = root / "memory.sqlite3"
        old = path.read_bytes()
        scan = await p.api_transfer_preview({"switch": True})
        self.assertTrue(scan["target"]["backup"])
        self.assertEqual(path.read_bytes(), old)
        with patch.object(
            jobs.config_web, "persist_host_config", side_effect=OSError()
        ):
            await self.transfer(p, {"switch": True}, fails=True)
        self.assertEqual(p._backend_name, "postgres")
        self.assertFalse(list(root.glob("*.bak_*")))
        self.assertEqual(targets.sqlite_check(path)[0]["counts"][copier.SUMMARY], 131)
        p._config.embedding_dims = p.plugin_cfg["embedding_dims"] = 768
        await self.transfer(p, {"switch": False, "filename": "extra.db"})
        p._config.embedding_dims = p.plugin_cfg["embedding_dims"] = 1024
        self.assertEqual(p._backend_name, "postgres")
        self.assertTrue((root / "extra.db").exists())
        session = FakeSession(sid="123", stype="dm")

        async def copy_with_turns(source, target, status):
            self.assertTrue(p._transfer.paused)
            with self.assertRaises(main.HTTPException):
                await p.api_memory_summary_delete(1)
            for mid in ("msg-one", "msg-two"):
                await p.observe_message(
                    SimpleNamespace(
                        session=session, message=make_msg("u1", mid, mid=mid)
                    )
                )
                await p.ctx.event_bus.fire(
                    "session_memory_updated", {"session": session.sid}
                )
            self.assertNotIn(session.sid, p._retain_pending)
            await copier.copy_database(source, target, status)

        previous = await p.api_memory_config_get()
        blocked, release = asyncio.Event(), asyncio.Event()
        save = p._save_retain_pending

        async def slow_save(sid):
            if sid == session.sid:
                blocked.set()
                await release.wait()
            await save(sid)

        with (
            patch.object(jobs, "copy_database", copy_with_turns),
            patch.object(p, "_save_retain_pending", slow_save),
        ):
            # An outstanding recall must commit before the transfer snapshot.
            async with p._db.pool.acquire() as c, c.transaction():
                await c.fetchval(
                    "SELECT id FROM memory_chat_summary WHERE id=132 FOR UPDATE"
                )
                p._memory_kernel._fire_reinforcement([{"document_id": "new"}])
                self.assertTrue(p._memory_kernel._reinforce_tasks)
                job = asyncio.create_task(self.transfer(p, {"switch": True}))
                for _ in range(300):
                    if p._transfer.paused or job.done():
                        break
                    await asyncio.sleep(0.01)
                self.assertTrue(p._transfer.paused)
                await asyncio.sleep(0.1)
                self.assertEqual(p._transfer.status["stage"], "等待在途写入完成")
            try:
                await asyncio.wait_for(blocked.wait(), 10)
                self.assertTrue(p._transfer.status["running"])
                self.assertEqual(p._transfer.status["stage"], "保存暂存对话")
            finally:
                release.set()
                await job
        self.assertNotIn("warning", p._transfer.status)
        with self.assertRaises(main.HTTPException) as stale:
            await p.api_memory_config_put(
                {"values": {"recall_top_k": 9}, "revision": previous["revision"]}
            )
        self.assertEqual(stale.exception.status_code, 409)
        with self.assertRaises(main.HTTPException) as legacy:
            await p.api_memory_config_put({"values": previous["values"]})
        self.assertEqual(legacy.exception.status_code, 409)
        current = await p.api_memory_config_get()
        status = await p.api_transfer_status()
        self.assertEqual(status["revision"], current["revision"])
        self.assertNotEqual(status["revision"], previous["revision"])
        result = await p.api_memory_config_put(
            {"values": {"recall_top_k": 9}, "revision": current["revision"]}
        )
        self.assertTrue(result["saved"])
        self.assertNotEqual(result["revision"], current["revision"])
        self.assertEqual(p._backend_name, "sqlite")
        self.assertFalse(p._transfer.events)
        self.assertEqual(p._retain_pending[session.sid]._retain_rounds, 2)
        async with p._db.pool.acquire() as c:
            self.assertEqual(
                await c.fetchval(
                    "SELECT recall_count FROM memory_chat_summary WHERE id=132"
                ),
                1,
            )
            row = await c.fetchval(
                "SELECT payload FROM memory_retain_pending WHERE session_key=$1",
                session.sid,
            )
            self.assertLess(row.index("msg-one"), row.index("msg-two"))
        self.assertEqual(len(list(root.glob("memory.sqlite3.bak_*"))), 1)
        self.assertEqual(p._db.sqlite_path, str(path))
        self.assertIs(p._memory_kernel.db, p._db)
        self.assertIs(p._backfill_task._db, p._db)
        self.assertEqual(
            json.loads((root / (p._plugin_id() + ".json")).read_text())[
                "storage_backend"
            ],
            "sqlite",
        )
        async with p._db.pool.acquire() as c:
            self.assertEqual(
                await c.fetchval("SELECT count(*) FROM memory_chat_summary"), 132
            )
            self.assertEqual(
                await c.fetchval(
                    "SELECT count(*) FROM memory_chat_summary_fts WHERE memory_chat_summary_fts MATCH 'hello'"
                ),
                131,
            )
            row = await c.fetchrow("SELECT * FROM memory_chat_summary WHERE id=1")
            self.assertEqual(
                (
                    row["archived"],
                    row["archived_at"],
                    row["last_recall_at"],
                    row["recall_count"],
                ),
                (1, stamp, stamp, 7),
            )
            self.assertEqual(row["embedding"], vector)
            self.assertEqual(
                await c.fetchval(
                    "SELECT replaced_by FROM memory_fact_cluster WHERE id=1"
                ),
                2,
            )
            self.assertEqual(
                await c.fetchval(
                    "SELECT updated_at FROM memory_retain_pending WHERE session_key='test'"
                ),
                stamp[:-1] + "+00:00",
            )

    async def check_cli_preview(self, root, dsn):
        cfg = root / "cli.json"
        cfg.write_text(json.dumps({"dsn": dsn}))

        def run(path):
            result = subprocess.run(
                [
                    sys.executable,
                    str(jobs.ROOT / "migrate_backend.py"),
                    "--config",
                    str(cfg),
                    "--sqlite-path",
                    str(path),
                    "--dry-run",
                    "--force",
                ],
                capture_output=True,
                timeout=15,
            )
            self.assertEqual(result.returncode, 0)
            self.assertIn(b"dry-run", result.stdout)
            return result.stdout

        absent = root / "absent" / "target.db"
        source = await jobs.asyncpg.connect(dsn)
        try:
            await source.execute(
                "INSERT INTO _memory_local_migrations(version,name) VALUES(99,'future')"
            )
            result = await asyncio.to_thread(
                subprocess.run,
                [
                    sys.executable,
                    str(jobs.ROOT / "migrate_backend.py"),
                    "--config",
                    str(cfg),
                    "--sqlite-path",
                    str(absent),
                ],
                capture_output=True,
                timeout=15,
            )
            self.assertEqual(result.returncode, 2)
            self.assertFalse(absent.parent.exists())
            await source.execute(
                "DELETE FROM _memory_local_migrations WHERE version=99"
            )
        finally:
            await source.close()
        await asyncio.to_thread(run, absent)
        self.assertFalse(absent.parent.exists())
        path = root / "preview.db"
        make_db(path, 1)
        with closing(sqlite3.connect(path)) as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("INSERT INTO memory_chat_summary VALUES (2)")
            c.commit()

            def snapshot():
                return {
                    f.name: (f.read_bytes(), f.stat().st_mtime_ns)
                    for f in root.glob("preview.db*")
                }

            before = snapshot()
            result = await asyncio.to_thread(run, path)
            self.assertIn(b"target=2", result)
            self.assertEqual(before, snapshot())

    async def transfer(self, p, options, fails=False):
        preview = await p.api_transfer_preview(options)
        body = {"confirm": True, "token": preview["token"]}
        await p.api_transfer_start(body)
        with self.assertRaises(main.HTTPException):
            await p.api_transfer_start(body)
        await p._transfer.task
        job = p._transfer.status
        self.assertEqual("error" in job, fails, job)
        self.assertFalse(p._transfer.paused)
        self.assertTrue(p._backfill_task.running)


if __name__ == "__main__":
    unittest.main()
