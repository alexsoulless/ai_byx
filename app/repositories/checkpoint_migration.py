"""Import LangGraph checkpoints from the SQLite saver into PostgreSQL.

Checkpoint payloads are passed through the saver's public ``aput`` API so
PostgreSQL can split channel values into its checkpoint/blob representation.
Pending writes are copied as serialized rows because that is the only way to
preserve their original ``task_path`` and serialized value bytes.
"""

from __future__ import annotations

import json
import sqlite3

import psycopg
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer


async def import_checkpoints(
    source: sqlite3.Connection, destination: psycopg.AsyncConnection
) -> None:
    """Copy all SQLite checkpoints and pending writes into initialized PostgreSQL tables.

    The caller owns the destination transaction. This function never commits or
    creates a transaction, and intentionally does not run PostgreSQL ``setup``.
    """
    # Both savers use the checkpoint-core JsonPlusSerializer default. Decode
    # only the checkpoint payload; aput re-encodes it into PostgreSQL's native
    # JSONB + checkpoint_blobs layout. Avoid importing the SQLite saver package,
    # which is not a production dependency.
    serde = JsonPlusSerializer()
    saver = AsyncPostgresSaver(destination)
    checkpoint_rows = source.execute(
        "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
        "type, checkpoint, metadata FROM checkpoints "
        "ORDER BY thread_id, checkpoint_ns, checkpoint_id"
    )
    try:
        for thread_id, checkpoint_ns, checkpoint_id, parent_id, type_tag, payload, metadata in checkpoint_rows:
            checkpoint = serde.loads_typed((type_tag, payload))
            if checkpoint["id"] != checkpoint_id:
                raise ValueError(f"Идентификатор контрольной точки не совпадает с ключом {checkpoint_id}.")
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_id,
                }
            }
            await saver.aput(
                config,
                checkpoint,
                json.loads(metadata) if metadata is not None else {},
                checkpoint.get("channel_versions", {}),
            )
    finally:
        checkpoint_rows.close()

    # langgraph-checkpoint-postgres schema (BasePostgresSaver.MIGRATIONS,
    # checkpoint_writes): key is (thread_id, checkpoint_ns, checkpoint_id,
    # task_id, idx); task_path was added by migration v9. SQLite's equivalent
    # schema is created by SqliteSaver.setup(). Raw row copying keeps task paths,
    # sparse write indices, NULL type tags, and serialized bytes intact.
    columns = {row[1] for row in source.execute("PRAGMA table_info(writes)")}
    task_path = "COALESCE(task_path, '')" if "task_path" in columns else "''"
    write_rows = source.execute(
        "SELECT thread_id, checkpoint_ns, checkpoint_id, task_id, "
        f"{task_path}, idx, channel, type, value "
        "FROM writes ORDER BY thread_id, checkpoint_ns, checkpoint_id, task_id, idx"
    )
    try:
        async with destination.cursor() as target:
            await target.executemany(
                """
                INSERT INTO checkpoint_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, blob)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                write_rows,
            )
    finally:
        write_rows.close()
