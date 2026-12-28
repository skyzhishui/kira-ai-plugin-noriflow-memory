"""Transactional, bidirectional transfer between the two memory schemas."""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path

from .db import sqlite_parse_ts
from .db.base import _MIGRATION_NAME_RE
from .migrate_backend import (
    _INT_KEYS,
    _JSON_KEYS,
    _TABLES,
    _TS_KEYS,
    _convert_row,
    _fmt_pending_ts,
)

PENDING = "memory_retain_pending"
KV = "_memory_local_kv"
SUMMARY = "memory_chat_summary"
COLUMNS = {
    spec["name"]: spec["cols"]
    .replace("embedding::text AS embedding", "embedding")
    .split(", ")
    for spec in _TABLES
}
COLUMNS[PENDING] = ["session_key", "payload", "updated_at"]
COLUMNS[KV] = ["key", "value", "updated_at"]
BATCH = 128


class TransferError(Exception):
    """Safe, credential-free detail for the operator."""


def latest_version(pg):
    directory = Path(__file__).parent / ("migrations" if pg else "migrations_sqlite")
    return max(
        int(match.group(1))
        for path in directory.glob("*.sql")
        if (match := _MIGRATION_NAME_RE.match(path.name))
    )


async def check_schema(conn, pg, *, source=True, legacy_cli=False):
    """Compare physical columns, including unknown fields omitted by the copy plan."""
    role = "源库" if source else "目标库"
    version = await conn.fetchval("SELECT max(version) FROM _memory_local_migrations")
    current = latest_version(pg)
    # CLI supports sources predating the pending table and generated search column.
    legacy = (
        legacy_cli and pg and source and version is not None and 11 <= version < current
    )
    if version != current and not legacy:
        raise TransferError(f"{role}结构版本与当前插件不一致，请使用匹配的版本迁移。")
    if pg:
        tables = await conn.fetch("""SELECT c.relname FROM pg_catalog.pg_class c
            WHERE c.relkind IN ('r','p','f') AND pg_catalog.pg_table_is_visible(c.oid)
              AND (left(c.relname,7)='memory_' OR left(c.relname,8)='_memory_')""")
    else:
        tables = await conn.fetch(
            "SELECT name FROM sqlite_master WHERE type='table' AND (name GLOB 'memory_*' OR name GLOB '_memory_*')"
        )
    unknown = {r[0] for r in tables} - set(COLUMNS) - {"_memory_local_migrations"}
    if not pg:
        unknown -= {
            "memory_chat_summary_fts" + suffix
            for suffix in ("", "_data", "_idx", "_content", "_docsize", "_config")
        }
    if unknown:
        raise TransferError(f"{role}含未支持的记忆表，请升级插件后再迁移。")
    for table, fields in COLUMNS.items():
        if pg:
            rows = await conn.fetch(
                """SELECT attname, attgenerated FROM pg_catalog.pg_attribute
                WHERE attrelid=to_regclass($1) AND attnum>0 AND NOT attisdropped""",
                table,
            )
            actual = {
                r[0]
                for r in rows
                if not (table == SUMMARY and r[0] == "tsv" and r[1] in (b"s", "s"))
            }
        else:
            actual = {r[1] for r in await conn.fetch(f"PRAGMA table_xinfo({table})")}
        if legacy and table == PENDING and version < 13 and not actual:
            continue
        if actual != set(fields):
            raise TransferError(f"{role} {table} 字段与迁移清单不一致，已阻止迁移。")


async def counts(conn, pg, *, optional=False):
    result = {}
    for table, columns in COLUMNS.items():
        if optional and not await conn.fetchval("SELECT to_regclass($1)::text", table):
            result[table] = 0
            continue
        result[table] = await conn.fetchval(f"SELECT count(*) FROM {table}")
        if not optional and "embedding" in columns:
            dims = "vector_dims(embedding)" if pg else "length(embedding)"
            expected = 1024 if pg else 4096
            if await conn.fetchval(
                f"SELECT EXISTS(SELECT 1 FROM {table} WHERE embedding IS NOT NULL AND {dims} <> {expected})"
            ):
                raise TransferError(
                    "已有向量维度不兼容，PostgreSQL 要求全部非空向量为 1024 维。"
                )
    return result


def _to_pg(row):
    data = dict(row)
    for key, value in data.items():
        if value is None:
            continue
        if key == "embedding":
            if not isinstance(value, bytes) or len(value) != 4096:
                raise TransferError("向量格式错误，需要 1024 维 float32。")
            data[key] = json.dumps(struct.unpack("<1024f", value), allow_nan=False)
        elif key in _JSON_KEYS:
            data[key] = json.loads(value)
            if not isinstance(data[key], list):
                raise TransferError("数组字段格式错误。")
        elif key in _TS_KEYS:
            data[key] = sqlite_parse_ts(value)
            if data[key] is None:
                raise TransferError("数据含无法识别的时间戳。")
        elif key in _INT_KEYS:
            if value not in (0, 1):
                raise TransferError("布尔字段格式错误。")
            data[key] = bool(value)
        elif key == "score":
            # PG REAL has a narrower representation than SQLite REAL.
            data[key] = struct.unpack("<f", struct.pack("<f", value))[0]
    return data


def _to_sqlite(row):
    warnings = []
    data = _convert_row(dict(row), warnings)
    if warnings or (
        row.get("embedding") is not None and len(data["embedding"] or b"") != 4096
    ):
        raise TransferError("向量转换失败，已停止迁移。")
    if "payload" in data:
        data["updated_at"] = _fmt_pending_ts(row["updated_at"])
    return data


def _normalized(row, pg):
    # Normalize JSONB ordering, vector text precision and time zone offsets.
    data = _to_sqlite(row) if pg else _to_sqlite(_to_pg(row))
    if "payload" in data:
        data["payload"] = json.loads(data["payload"])
    return data


def _select(columns, pg):
    return ",".join(
        "embedding::text AS embedding" if pg and k == "embedding" else k
        for k in columns
    )


async def _copy_table(src, dst, table, to_pg, notify):
    columns = COLUMNS[table]
    key = columns[0]
    fields = _select(columns, not to_pg)
    target_fields = _select(columns, to_pg)
    params = ",".join(f"${i}" for i in range(1, len(columns) + 1))
    insert = f"INSERT INTO {table} ({','.join(columns)}) VALUES ({params})"
    last = None
    total = 0
    while True:
        where = "" if last is None else f"WHERE {key} > $1"
        rows = await src.fetch(
            f"SELECT {fields} FROM {table} {where} ORDER BY {key} LIMIT {BATCH}",
            *([] if last is None else [last]),
        )
        if not rows:
            break
        convert = _to_pg if to_pg else _to_sqlite
        converted = await asyncio.to_thread(
            lambda rows=rows, convert=convert: [convert(dict(r)) for r in rows]
        )
        await dst.executemany(insert, [tuple(r[k] for k in columns) for r in converted])
        marks = ",".join(f"${i}" for i in range(1, len(rows) + 1))
        check = await dst.fetch(
            f"SELECT {target_fields} FROM {table} WHERE {key} IN ({marks})",
            *(r[key] for r in rows),
        )

        def verify(check=check, converted=converted):
            by_key = {r[key]: r for r in check}
            for item in converted:
                found = by_key.get(item[key])
                if found is None or _normalized(item, to_pg) != _normalized(
                    dict(found), to_pg
                ):
                    raise TransferError(f"{table} 回读校验失败，迁移已回滚。")

        await asyncio.to_thread(verify)
        last = rows[-1][key]
        total += len(rows)
        notify(table, len(rows))
    if to_pg and key == "id" and total:
        await dst.fetchval(
            "SELECT setval(pg_get_serial_sequence($1,'id'), $2, true)",
            table,
            max(1, last),
        )
    return total


async def _verify_indexes(conn, pg):
    if pg:
        valid = await conn.fetchval("""SELECT count(*) FROM pg_index WHERE indisvalid AND indexrelid IN
            (to_regclass('idx_mcs_tsv'),to_regclass('idx_mcs_hnsw'),to_regclass('idx_mfc_hnsw'))""")
        if valid != 3 or await conn.fetchval(
            "SELECT EXISTS(SELECT 1 FROM memory_chat_summary WHERE tsv IS DISTINCT FROM to_tsvector('simple',search_text))"
        ):
            raise TransferError("PostgreSQL 检索索引校验失败。")
    else:
        await conn.execute(
            "INSERT INTO memory_chat_summary_fts(summary_id,text) SELECT id,search_text FROM memory_chat_summary WHERE coalesce(search_text,'') <> ''"
        )
        await conn.execute(
            "INSERT INTO memory_chat_summary_fts(memory_chat_summary_fts) VALUES('integrity-check')"
        )
        if await conn.fetchval(
            "SELECT count(*) FROM memory_chat_summary_fts"
        ) != await conn.fetchval(
            "SELECT count(*) FROM memory_chat_summary WHERE coalesce(search_text,'') <> ''"
        ):
            raise TransferError("SQLite 全文索引校验失败。")
    for table, key in (
        ("memory_user_profile", "cluster_id"),
        ("memory_fact_cluster", "replaced_by"),
    ):
        if await conn.fetchval(
            f"SELECT EXISTS(SELECT 1 FROM {table} a LEFT JOIN memory_fact_cluster c ON c.id=a.{key} WHERE a.{key} IS NOT NULL AND c.id IS NULL)"
        ):
            raise TransferError("存在缺失的画像或更正关联，请检查源库。")


async def copy_database(source, target, status):
    """Copy a stable source snapshot and verify every batch before commit."""
    to_pg = target.dialect == "postgres"
    async with source.pool.acquire() as src, target.pool.acquire() as dst:
        snapshot = (
            src.transaction()
            if to_pg
            else src.transaction(isolation="repeatable_read", readonly=True)
        )
        async with snapshot, dst.transaction():
            if to_pg:
                await dst.execute("SET LOCAL lock_timeout = '5s'")
                await dst.execute(
                    "LOCK TABLE " + ",".join(COLUMNS) + " IN EXCLUSIVE MODE"
                )
            await check_schema(src, not to_pg)
            await check_schema(dst, to_pg, source=False)
            if any((await counts(dst, to_pg)).values()):
                raise TransferError("目标库已有数据，已停止迁移。")
            expected = await counts(src, not to_pg)
            status.update(total=sum(expected.values()), copied=0, counts=expected)

            def notify(table, size):
                status.update(table=table, copied=status["copied"] + size)

            for table in COLUMNS:
                status.update(stage="复制与回读校验", table=table)
                if await _copy_table(src, dst, table, to_pg, notify) != expected[table]:
                    raise TransferError(f"{table} 行数校验失败。")
            status.update(stage="验证索引和关联", table="")
            if await counts(dst, to_pg) != expected:
                raise TransferError("迁移后数据量不一致。")
            await _verify_indexes(dst, to_pg)
