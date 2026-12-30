"""Destination checks and safe publication of a verified SQLite database."""

from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

import asyncpg

from .storage_copy import COLUMNS, SUMMARY, TransferError, counts, latest_version


def pg_address(dsn):
    """Allow only a network DSN and standard TLS modes from the web form."""
    url = urlsplit(dsn)
    name = unquote(url.path[1:])
    # Python 3.10 rejects an empty query under strict parsing.
    options = (
        parse_qsl(url.query, keep_blank_values=True, strict_parsing=True)
        if url.query
        else []
    )
    if (
        url.scheme not in ("postgresql", "postgres")
        or not url.hostname
        or not url.username
        or not url.path.startswith("/")
        or not name
        or len(name.encode()) > 63
        or name.lower() in {"template0", "template1"}
        or url.fragment
        or any(c in unquote(url.hostname) for c in "/,\\")
        or any(ord(c) < 32 for c in name)
        or "/" in name
        or any(
            k != "sslmode"
            or v
            not in {"disable", "allow", "prefer", "require", "verify-ca", "verify-full"}
            for k, v in options
        )
    ):
        raise TransferError(
            "请填写包含账号、主机和库名的 PostgreSQL 连接串，仅支持 sslmode 参数。"
        )
    return name


async def pg_preflight(conn):
    """Reject shared schemas and objects shadowed via the search path before DDL."""
    allowed = set(COLUMNS) | {"_memory_local_migrations"}
    objects = await conn.fetch(
        """
        SELECT n.nspname=current_schema() AS local_schema, c.relname, c.relkind::text
        FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
        WHERE c.relkind IN ('r','p','f','v','m','S')
          AND (n.nspname=current_schema() OR
              (c.relname=ANY($1::text[]) AND pg_table_is_visible(c.oid)))
    """,
        sorted(allowed),
    )
    sequences = {f"{name}_id_seq" for name, cols in COLUMNS.items() if cols[0] == "id"}
    for local, name, kind in objects:
        if not local or not (
            (kind == "r" and name in allowed) or (kind == "S" and name in sequences)
        ):
            raise TransferError("目标架构含非插件对象或跨架构同名表，请选择独立空库。")
    if objects:
        names = {row[1] for row in objects}
        if not {SUMMARY, "_memory_local_migrations"} <= names:
            raise TransferError("目标存在无法识别的同名表，请使用独立空库。")
        version = await conn.fetchval(
            "SELECT max(version) FROM _memory_local_migrations"
        )
        if not version or version > latest_version(True):
            raise TransferError("无法识别目标 PostgreSQL 的结构版本。")
    sizes = await counts(conn, True, optional=True)
    if any(sizes.values()):
        raise TransferError("目标 PostgreSQL 已有记忆或运行数据，请选择空库。")
    return sizes


async def _check_vector_setup(conn):
    """Check the default extension version without running DDL during preview."""
    allowed = await conn.fetchval(
        """
        SELECT r.rolsuper OR NOT v.superuser OR v.trusted
        FROM pg_catalog.pg_available_extensions a
        JOIN pg_catalog.pg_available_extension_versions v
          ON v.name=a.name AND v.version=a.default_version
        JOIN pg_catalog.pg_roles r ON r.rolname=current_user
        WHERE a.name='vector'
        """
    )
    if allowed is None:
        raise TransferError("服务器尚未安装 pgvector。")
    if not allowed:
        raise TransferError(
            "初始化账号无权启用 vector 扩展，请提供管理员连接串或先在目标库启用扩展。"
        )


async def pg_check(dsn, allow_create, *, execute=False, admin_dsn=""):
    name = pg_address(dsn)
    user = unquote(urlsplit(dsn).username)
    if admin_dsn:
        pg_address(admin_dsn)
        regular, admin_url = urlsplit(dsn), urlsplit(admin_dsn)
        if (regular.hostname, regular.port or 5432) != (
            admin_url.hostname,
            admin_url.port or 5432,
        ):
            raise TransferError("临时管理员和日常账号须连接同一主机及端口。")

    async def connect(database, *, privileged=False):
        return await asyncpg.connect(
            admin_dsn if privileged and admin_dsn else dsn,
            database=database,
            timeout=8,
            command_timeout=20,
        )

    try:
        conn = await connect(name)
    except asyncpg.InvalidCatalogNameError:
        if not allow_create:
            raise TransferError("目标库不存在，请启用自动建库或手动创建。") from None
        maintenance = "postgres" if name != "postgres" else "template1"
        if admin_dsn:
            # The target does not exist yet. Authenticate the daily account
            # against the maintenance DB before allowing any CREATE DATABASE.
            try:
                daily = await connect(maintenance)
            except asyncpg.InsufficientPrivilegeError:
                raise TransferError(
                    "自动建库前需用日常账号连接维护库，请授予连接权限或手动建库。"
                ) from None
            await daily.close()
        admin = await connect(maintenance, privileged=True)
        try:
            if not await admin.fetchval(
                "SELECT rolcreatedb OR rolsuper FROM pg_roles WHERE rolname=current_user"
            ):
                raise TransferError("账号无 CREATEDB 权限，请先创建目标库。")
            await _check_vector_setup(admin)
            if not await admin.fetchval(
                "SELECT EXISTS(SELECT 1 FROM pg_roles WHERE rolname=$1 AND rolcanlogin)",
                user,
            ):
                raise TransferError("日常连接账号不存在或不能登录。")
            if not execute:
                return {
                    "name": name,
                    "create": True,
                    "enable": True,
                    "counts": dict.fromkeys(COLUMNS, 0),
                }
            quoted = await admin.fetchval("SELECT quote_ident($1)", name)
            owner = await admin.fetchval("SELECT quote_ident($1)", user)
            await admin.execute(f"CREATE DATABASE {quoted} OWNER {owner}")
        finally:
            await admin.close()
        conn = await connect(name)
    try:
        async with conn.transaction(readonly=True):
            installed = await conn.fetchval(
                "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname='vector')"
            )
            if not installed and not admin_dsn:
                await _check_vector_setup(conn)
            if not await conn.fetchval(
                "SELECT has_schema_privilege(current_schema(), 'CREATE')"
            ):
                raise TransferError("账号缺少当前架构的建表权限。")
            sizes = await pg_preflight(conn)
            if not installed and admin_dsn:
                setup = await connect(name, privileged=True)
                try:
                    await _check_vector_setup(setup)
                    if execute:
                        await setup.execute("CREATE EXTENSION IF NOT EXISTS vector")
                finally:
                    await setup.close()
            return {
                "name": name,
                "create": False,
                "enable": not installed,
                "counts": sizes,
            }
    finally:
        await conn.close()


def sqlite_path(root, configured, filename):
    path = Path(configured) if configured else root / "memory.sqlite3"
    if filename:
        if any(c == ":" or ord(c) < 32 or 127 <= ord(c) <= 159 for c in filename):
            raise TransferError("SQLite 文件名不能包含冒号或控制字符。")
        filename = filename.strip()
        if (
            Path(filename).name != filename
            or filename.startswith(".")
            or "\\" in filename
            or len(filename.encode()) > 180
            or not filename.lower().endswith((".sqlite3", ".sqlite", ".db"))
        ):
            raise TransferError(
                "请输入单个 .sqlite3、.sqlite 或 .db 文件名。目录沿用 SQLite 存储设置。"
            )
        path = path.with_name(filename)
    return path.absolute()


def _stamp(path):
    result = []
    for suffix in ("", "-wal", "-journal"):
        file = Path(str(path) + suffix)
        if file.is_symlink():
            raise TransferError("目标文件或日志为符号链接，已拒绝迁移。")
        if file.exists():
            info = file.stat()
            if not file.is_file() or info.st_nlink != 1:
                raise TransferError("目标必须为独立的普通数据库文件。")
            result.append(
                (
                    info.st_dev,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                )
            )
        else:
            result.append(None)
    shm = Path(str(path) + "-shm")
    if result[2] or shm.is_symlink() or (not result[0] and (result[1] or shm.exists())):
        raise TransferError("发现未处理的 SQLite 日志，请先恢复原库。")
    return result


def sqlite_check(path, *, inspect_rows=None):
    stamp = _stamp(path)
    parent = next((p for p in path.parents if p.exists()), None)
    if not parent or not parent.is_dir() or not os.access(parent, os.W_OK):
        raise TransferError("目标目录不可写。")
    sizes = dict.fromkeys(COLUMNS, 0)
    if stamp[0] and stamp[0][2]:
        # Inspect a private copy if WAL exists. Opening the actual database
        # even in ro mode can create a shared-memory sidecar.
        with tempfile.TemporaryDirectory() as tmp:
            check = path
            mode = "?mode=ro&immutable=1"
            if stamp[1]:
                check = Path(tmp) / "check.sqlite3"
                shutil.copyfile(path, check)
                shutil.copyfile(str(path) + "-wal", str(check) + "-wal")
                mode = "?mode=ro"
            with closing(sqlite3.connect(check.as_uri() + mode, uri=True)) as conn:
                conn.execute("PRAGMA trusted_schema=OFF")
                if conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise TransferError("SQLite 完整性检查失败。")
                tables = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                if tables and not {SUMMARY, "_memory_local_migrations"} <= tables:
                    raise TransferError("目标文件并非可识别的 NoriFlow 记忆库。")
                allowed = set(COLUMNS) | {"_memory_local_migrations", "sqlite_sequence"}
                if any(
                    t not in allowed
                    and not t.startswith(("memory_chat_summary_fts", "sqlite_stat"))
                    for t in tables
                ):
                    raise TransferError("目标文件含其他业务表，请选择独立文件。")
                if tables and (
                    conn.execute(
                        "SELECT max(version) FROM _memory_local_migrations"
                    ).fetchone()[0]
                    or 0
                ) > latest_version(False):
                    raise TransferError("目标 SQLite 结构版本高于当前插件。")
                for table in tables.intersection(COLUMNS):
                    sizes[table] = conn.execute(
                        f"SELECT count(*) FROM {table}"
                    ).fetchone()[0]
                if inspect_rows:
                    inspect_rows(conn, tables)
        if stamp != _stamp(path):
            raise TransferError("目标文件正在变化，请停止写入后重试。")
    return {
        "name": str(path),
        "counts": sizes,
        "backup": bool(stamp[0]),
        "exists": bool(stamp[0]),
        "bytes": stamp[0][2] if stamp[0] else 0,
    }, stamp


@contextmanager
def _seal(path, *, expected=None, stamp=None):
    """Keep the exclusive transaction open through the caller's file operation."""
    # Switching out of WAL needs an exclusive lock and fails on busy readers.
    with closing(
        sqlite3.connect(
            path.as_uri() + "?mode=rw", uri=True, timeout=1, isolation_level=None
        )
    ) as conn:
        # Observe the version before rechecking the preview. WAL checkpointing
        # changes file metadata, but commits by other connections also change
        # this connection's data_version even when row counts stay the same.
        version = conn.execute("PRAGMA data_version").fetchone()
        if stamp is not None:
            current = _stamp(path)
            # Opening a WAL database can create an empty log.
            if not stamp[1] and current[1] and current[1][2] == 0:
                current[1] = None
            if current != stamp:
                raise TransferError("目标文件已变化，请重新扫描。")
        if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
            raise TransferError("SQLite 正在使用中，无法完成 WAL 写回。")
        if conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0].lower() != "delete":
            raise TransferError("无法安全关闭 SQLite 日志。")
        # On a zero-byte file BEGIN EXCLUSIVE initializes page one. Keep its
        # rollback journal off the live path and let close roll back that page.
        if not path.stat().st_size:
            conn.execute("PRAGMA journal_mode=MEMORY")
        conn.execute("BEGIN EXCLUSIVE")
        if conn.execute("PRAGMA data_version").fetchone() != version:
            raise TransferError("目标库数据已变化，请重新扫描。")
        if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() not in (
            "delete",
            "memory",
        ):
            raise TransferError("SQLite 日志模式已变化，请关闭其他连接。")
        if expected is not None:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            for name, count in expected.items():
                actual = (
                    conn.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
                    if name in tables
                    else 0
                )
                if actual != count:
                    raise TransferError("目标库数据已变化，请重新扫描。")
        if conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise TransferError("SQLite 文件校验失败。")
        if any(Path(str(path) + s).exists() for s in ("-wal", "-shm", "-journal")):
            raise TransferError("SQLite 日志仍在使用，请关闭其他连接。")
        # No SQL writes after BEGIN. Closing rolls back and releases the lock
        # only after the rename (or after the caller unwinds on failure).
        yield


@contextmanager
def _guard_target(path, **kwargs):
    """Protect the live name from SQLite writers through publication or rollback."""
    with _seal(path, **kwargs):
        if os.name != "nt":
            yield
            return
        # SQLite's Windows VFS does not share DELETE. Capture the identity and
        # change counter while SQLite still holds the exclusive lock. At this
        # point WAL is checkpointed and rollback journaling is in effect.
        from .storage_windows import guard

        before = _stamp(path)
        with path.open("rb") as db:
            header = db.read(100)

    # Detect a commit or replacement during the handoff. An open writer blocks
    # guard acquisition, and a completed WAL write leaves a changed sidecar.
    with guard(path) as current:
        if current != header or _stamp(path) != before:
            raise TransferError("目标库数据已变化，请重新扫描。")
        yield


class RollbackReplaceError(TransferError):
    """Restoring the backup failed while the rejected database is still live."""


def _replace(source, target):
    if os.name == "nt":
        from .storage_windows import replace

        replace(source, target)
    else:
        os.replace(source, target)


def _move_new(source, target):
    # A normal rename can overwrite an existing backup on Unix.
    os.link(source, target)
    try:
        source.unlink()
    except BaseException:
        target.unlink()
        raise


class SQLitePublication:
    """Keep the previous file until the verified copy is live and config saved."""

    def __init__(self, path, stamp, keep, *, expected=None):
        self.path, self.stamp = path, stamp
        # Never discard an existing file based on a previous empty scan.
        self.keep = bool(stamp[0])
        self.expected = (
            expected
            if expected is not None
            else (None if keep else dict.fromkeys(COLUMNS, 0))
        )
        self.old = None
        self.live = None

    def stage(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(
            prefix=".noriflow-", suffix=".sqlite3", dir=self.path.parent
        )
        os.close(fd)
        self.temp = Path(name)
        return self.temp

    def publish(self):
        with _seal(self.temp):
            if _stamp(self.path) != self.stamp:
                raise TransferError("目标文件已变化，请重新扫描。")
            staged = self.temp.stat().st_ino
        if not self.stamp[0]:
            _move_new(self.temp, self.path)
            self.live = staged
            return
        with _guard_target(self.path, expected=self.expected, stamp=self.stamp):
            if _stamp(self.path)[0][:2] != self.stamp[0][:2]:
                raise TransferError("目标文件已被替换，请重新扫描。")
            suffix = datetime.now().strftime(".bak_%Y%m%d_%H%M%S")
            for i in range(1000):
                backup = self.path.with_name(
                    self.path.name + suffix + (f"_{i}" if i else "")
                )
                try:
                    os.link(self.path, backup)
                except FileExistsError:
                    continue
                self.old = backup
                break
            else:
                raise TransferError("无法分配唯一备份名。")
            # Keep the previous inode reachable through the backup while
            # atomically replacing the live path, even for a previously empty DB.
            try:
                if not self.old.samefile(self.path):
                    raise TransferError("目标文件已变化，请重新扫描。")
                _replace(self.temp, self.path)
            except BaseException:
                if self.path.exists() and self.old.samefile(self.path):
                    self.old.unlink()
                    self.old = None
                raise
            self.live = staged

    def finish(self, success):
        if not success and self.live is not None:
            if self.path.stat().st_ino != self.live:
                raise TransferError("目标文件已被外部替换，请人工核对备份。")
            with _guard_target(self.path):
                if self.path.stat().st_ino != self.live:
                    raise TransferError("目标文件已被外部替换，请人工核对备份。")
                if self.old:
                    try:
                        _replace(self.old, self.path)
                    except Exception as exc:
                        raise RollbackReplaceError(
                            "回滚替换失败：目标路径仍为未采用的新库，原库保留在备份路径。"
                            "请先核对备份并人工恢复，恢复前请勿使用目标库。"
                        ) from exc
                else:
                    _move_new(self.path, self.temp)
        if hasattr(self, "temp"):
            for suffix in ("", "-shm", "-wal", "-journal"):
                Path(str(self.temp) + suffix).unlink(missing_ok=True)
