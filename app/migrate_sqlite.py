"""Transfer a stopped bot's SQLite database to an empty PostgreSQL database."""

import argparse
import asyncio
import json
import os
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

from psycopg import sql

from app.access import normalize_username
from app.models import Trip
from app.repositories.checkpoint_migration import import_checkpoints
from app.repositories.database import Database

_COLUMNS = {
    "conversation_sessions": ("chat_id", "user_id", "conversation_id", "created_at", "last_user_at"),
    "app_settings": ("key", "value"),
    "processed_messages": ("chat_id", "message_id", "user_id", "status", "created_at"),
    "unanswered_messages": (
        "chat_id", "message_id", "conversation_id", "text", "message_time", "checkpoint_id", "failure_code",
        "position",
    ),
    "pending_replies": ("chat_id", "message_id", "user_id", "username", "role", "thread_id", "reply",
                        "next_chunk", "retry_at"),
    "trips": ("trip_id", "driver_user_id", "driver_username", "data"),
    "operations": ("operation_key", "result"),
    "audit_log": ("id", "user_id", "role", "chat_id", "message_id", "action", "object_id",
                  "old_value", "new_value", "created_at"),
}
_CHECKPOINT_TABLES = {"checkpoints": "checkpoints", "writes": "checkpoint_writes"}


async def migrate_sqlite(path: Path, database: Database, *, driver_username: str) -> dict[str, int]:
    driver_username = normalize_username(driver_username)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as source:
        source.execute("BEGIN")
        tables = {name for (name,) in source.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if not tables.intersection((*_COLUMNS, *_CHECKPOINT_TABLES)):
            raise RuntimeError("В исходном файле не найдены таблицы бота.")

        await database.initialize()
        async with database.checkpointer():
            pass

        async with database.connect() as target:
            target_tables = (*_COLUMNS, *_CHECKPOINT_TABLES.values(), "checkpoint_blobs")
            await target.execute(sql.SQL("LOCK TABLE {} IN ACCESS EXCLUSIVE MODE NOWAIT").format(
                sql.SQL(", ").join(map(sql.Identifier, target_tables)),
            ))
            for table in target_tables:
                exists = await target.execute(sql.SQL("SELECT EXISTS (SELECT 1 FROM {}) AS present").format(
                    sql.Identifier(table),
                ))
                if (await exists.fetchone())["present"]:
                    raise RuntimeError(f"Целевая таблица {table} не пуста. Нужна чистая PostgreSQL-база.")

            trips, package_numbers = _read_trips(source, tables, driver_username)
            for table, columns in _COLUMNS.items():
                if table not in tables:
                    continue
                if table == "trips":
                    rows = trips
                elif table == "operations":
                    rows = _read_operations(source, package_numbers, driver_username)
                else:
                    fields = ", ".join("rowid" if name == "position" else name for name in columns)
                    rows = source.execute(f"SELECT {fields} FROM {table}")
                async with target.cursor() as cursor, cursor.copy(
                    sql.SQL("COPY {} ({}) FROM STDIN").format(
                        sql.Identifier(table), sql.SQL(", ").join(map(sql.Identifier, columns)),
                    )
                ) as copy:
                    for row in rows:
                        await copy.write_row(row)

            if tables.intersection(_CHECKPOINT_TABLES):
                await import_checkpoints(source, target)

            if package_numbers:
                next_package_number = max(package_numbers.values()) + 1
                await target.execute(
                    sql.SQL("ALTER SEQUENCE trips_document_package_number_seq RESTART WITH {}")
                    .format(sql.Literal(next_package_number))
                )

            # Preserve the next audit ID and the insertion order of unanswered turns.
            audit_sequence = (
                source.execute("SELECT seq FROM sqlite_sequence WHERE name = 'audit_log'").fetchone()
                if "sqlite_sequence" in tables else None
            )
            for table, column, minimum in (
                ("audit_log", "id", audit_sequence[0] if audit_sequence else 0),
                ("unanswered_messages", "position", 0),
            ):
                maximum = await target.execute(sql.SQL("SELECT max({}) AS maximum FROM {}").format(
                    sql.Identifier(column), sql.Identifier(table),
                ))
                next_id = max((await maximum.fetchone())["maximum"] or 0, minimum) + 1
                await target.execute(sql.SQL("ALTER TABLE {} ALTER COLUMN {} RESTART WITH {}").format(
                    sql.Identifier(table), sql.Identifier(column), sql.Literal(next_id),
                ))

            counts = {}
            for old, new in ({name: name for name in _COLUMNS} | _CHECKPOINT_TABLES).items():
                if old not in tables:
                    continue
                expected, = source.execute(f"SELECT count(*) FROM {old}").fetchone()
                result = await target.execute(sql.SQL("SELECT count(*) AS count FROM {}").format(
                    sql.Identifier(new),
                ))
                count = (await result.fetchone())["count"]
                if count != expected:
                    raise RuntimeError(f"{new}: перенесено {count} строк вместо {expected}.")
                counts[new] = count
            return counts


def _read_trips(
    source: sqlite3.Connection, tables: set[str], driver_username: str,
) -> tuple[list[tuple[Any, ...]], dict[str, int]]:
    if "trips" not in tables:
        return [], {}
    fields = {row[1] for row in source.execute("PRAGMA table_info(trips)")}
    username_field = "driver_username" if "driver_username" in fields else "NULL"
    rows = source.execute(
        f"SELECT trip_id, driver_user_id, {username_field}, data FROM trips "
        "ORDER BY julianday(json_extract(data, '$.created_at')), rowid"
    )
    next_number, = source.execute(
        "SELECT coalesce(max(json_extract(data, '$.document_package_number')), 0) + 1 FROM trips"
    ).fetchone()
    trips = []
    package_numbers = {}
    for trip_id, user_id, username, payload in rows:
        data = json.loads(payload)
        if data.get("document_package_number") is None:
            data["document_package_number"] = next_number
            next_number += 1
            payload = json.dumps(data, ensure_ascii=False)
        if username is None:
            username = driver_username
            data["driver_username"] = username
            data.update(Trip.model_validate(data).model_dump(mode="json"))
            payload = json.dumps(data, ensure_ascii=False)
        trips.append((trip_id, user_id, username, payload))
        package_numbers[trip_id] = data["document_package_number"]
    return trips, package_numbers


def _read_operations(
    source: sqlite3.Connection, package_numbers: dict[str, int], driver_username: str,
) -> Iterable[tuple[str, str]]:
    for key, payload in source.execute("SELECT operation_key, result FROM operations"):
        result = json.loads(payload)
        trip_id = result.get("trip_id")
        changed = False
        if trip_id in package_numbers and result.get("document_package_number") is None:
            result["document_package_number"] = package_numbers[trip_id]
            changed = True
        if "trip_id" in result and "driver_username" not in result:
            result["driver_username"] = driver_username
            changed = True
        yield key, json.dumps(result, ensure_ascii=False) if changed else payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path, help="Путь к SQLite-файлу остановленного бота")
    parser.add_argument("--driver-username", default=os.environ.get("DRIVER_TELEGRAM_USERNAME"))
    args = parser.parse_args()
    if not args.driver_username:
        parser.error("задайте DRIVER_TELEGRAM_USERNAME или --driver-username")
    database = Database(os.environ.get("DATABASE_URL", ""))
    try:
        counts = asyncio.run(
            migrate_sqlite(args.sqlite, database, driver_username=args.driver_username),
            loop_factory=asyncio.SelectorEventLoop,
        )
    except (RuntimeError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Перенос прерван: {error}\n")
    for table, count in counts.items():
        print(f"{table}: {count}")


if __name__ == "__main__":
    main()
