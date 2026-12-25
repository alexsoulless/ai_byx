import hashlib
import json
from datetime import UTC, date, datetime
from typing import Any
from uuid import uuid4

from app.access import Actor, Role, normalize_username
from app.models import LEGACY_TRIP_FIELD_DEFAULTS, Trip, TripFields
from app.repositories.database import Database


class TripRepository:
    def __init__(self, database: Database, driver_username: str) -> None:
        self.database = database
        self.driver_username = normalize_username(driver_username)

    async def initialize(self) -> None:
        await self.database.initialize()

    async def save(
        self,
        *,
        actor: Actor,
        chat_id: int,
        message_id: int,
        fields: TripFields,
        trip_id: str | None = None,
    ) -> Trip:
        """Validate, save, audit and deduplicate a mutation in one transaction."""
        if actor.role != Role.ADMIN and actor.username != self.driver_username:
            raise PermissionError("Рейс недоступен.")
        updating = trip_id is not None
        if trip_id is not None and not trip_id.strip():
            raise ValueError("Укажите идентификатор рейса для изменения.")
        changes = fields.model_dump(mode="json", exclude_unset=updating)
        if not changes:
            raise ValueError("Укажите данные рейса.")
        if not updating and not any(
            value is not None and value != ""
            for name, value in changes.items()
            if name != "status"
        ):
            raise ValueError("Укажите хотя бы одно известное поле рейса.")
        await self.initialize()
        action = "update_trip" if updating else "create_trip"
        # Older create keys included removed defaults and omitted cargo.
        operation_changes = changes if updating else LEGACY_TRIP_FIELD_DEFAULTS | changes
        if not updating and operation_changes["cargo"] is None:
            del operation_changes["cargo"]
        identity = json.dumps(
            [actor.user_id, chat_id, message_id, action, trip_id, operation_changes],
            sort_keys=True,
            ensure_ascii=False,
        )
        operation_key = hashlib.sha256(identity.encode()).hexdigest()
        async with self.database.connect() as db:
            await db.execute("LOCK TABLE trips IN SHARE ROW EXCLUSIVE MODE")
            old: Trip | None = None
            old_json: str | None = None
            if trip_id is not None:
                cursor = await db.execute("SELECT data FROM trips WHERE trip_id = %s", (trip_id,))
                row = await cursor.fetchone()
                if row is None:
                    raise ValueError("Рейс не найден. Уточните идентификатор.")
                old_json = row["data"]
                old = Trip.model_validate_json(old_json)
                self._require_access(actor, old)
            cursor = await db.execute(
                "SELECT result FROM operations WHERE operation_key = %s",
                (operation_key,),
            )
            prior = await cursor.fetchone()
            if prior:
                return Trip.model_validate_json(prior["result"])
            now = datetime.now(UTC)
            if old:
                data = old.model_dump()
                data.update(changes)
                data["updated_at"] = now
                if actor.role == Role.DRIVER:
                    data["driver_user_id"] = actor.user_id
                trip = Trip.model_validate(data)
            else:
                cursor = await db.execute(
                    "SELECT nextval('trips_document_package_number_seq') AS document_package_number"
                )
                row = await cursor.fetchone()
                document_package_number = row["document_package_number"]
                trip = Trip(
                    **changes,
                    trip_id=f"TR-{uuid4().hex[:12].upper()}",
                    document_package_number=document_package_number,
                    driver_username=self.driver_username,
                    driver_user_id=actor.user_id if actor.role == Role.DRIVER else None,
                    created_at=now,
                    updated_at=now,
                )
            await db.execute(
                """INSERT INTO trips (trip_id, driver_user_id, driver_username, data) VALUES (%s, %s, %s, %s)
                ON CONFLICT (trip_id) DO UPDATE SET
                    driver_user_id = EXCLUDED.driver_user_id, data = EXCLUDED.data""",
                (trip.trip_id, trip.driver_user_id, trip.driver_username, trip.model_dump_json()),
            )
            await db.execute(
                "INSERT INTO operations VALUES (%s, %s)",
                (operation_key, trip.model_dump_json()),
            )
            await db.execute(
                """INSERT INTO audit_log
                (user_id, role, chat_id, message_id, action, object_id, old_value, new_value, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    actor.user_id,
                    actor.role.value,
                    chat_id,
                    message_id,
                    action,
                    trip.trip_id,
                    old_json,
                    trip.model_dump_json(),
                    now.isoformat(),
                ),
            )
            await db.commit()
        return trip

    async def find(
        self,
        *,
        actor: Actor,
        trip_id: str | None = None,
        document_package_number: int | None = None,
        query: str = "",
        date_from: date | None = None,
        date_to: date | None = None,
        limit: int = 20,
        after_trip_id: str | None = None,
    ) -> list[dict[str, Any]]:
        await self.initialize()
        if date_from and date_to and date_to < date_from:
            raise ValueError("Конец периода раньше начала.")
        conditions: list[str] = []
        parameters: list[Any] = []
        if actor.role != Role.ADMIN:
            conditions.append("driver_username = %s")
            parameters.append(actor.username)
        if trip_id:
            conditions.append("trip_id = %s")
            parameters.append(trip_id)
        if document_package_number is not None:
            if not 0 < document_package_number < 2**63:
                raise ValueError("Укажите допустимый положительный номер комплекта документации.")
            conditions.append("(data::jsonb ->> 'document_package_number')::bigint = %s")
            parameters.append(document_package_number)
        if query.strip():
            conditions.append(
                "strpos(casefold((COALESCE(data::jsonb ->> 'origin', '') || ' ' || "
                "COALESCE(data::jsonb ->> 'destination', '') || ' ' || "
                "COALESCE(data::jsonb ->> 'customer_name', '')) COLLATE pg_unicode_fast), "
                "casefold(%s COLLATE pg_unicode_fast)) > 0"
            )
            parameters.append(query.strip())
        if date_from:
            conditions.append("data::jsonb ->> 'planned_loading_date' >= %s")
            parameters.append(date_from.isoformat())
        if date_to:
            conditions.append("data::jsonb ->> 'planned_loading_date' <= %s")
            parameters.append(date_to.isoformat())
        async with self.database.connect() as db:
            if after_trip_id is not None:
                cursor = await db.execute(
                    "SELECT data::jsonb ->> 'created_at' AS created_at, driver_username "
                    "FROM trips WHERE trip_id = %s",
                    (after_trip_id,),
                )
                anchor = await cursor.fetchone()
                if anchor is None or (actor.role != Role.ADMIN and anchor["driver_username"] != actor.username):
                    raise ValueError("Продолжение поиска недоступно. Начните поиск заново.")
                conditions.append(
                    "((data::jsonb ->> 'created_at') COLLATE \"C\", trip_id COLLATE \"C\") < (%s, %s)"
                )
                parameters.extend((anchor["created_at"], after_trip_id))

            where = " AND ".join(conditions) or "1 = 1"
            parameters.append(max(1, min(limit, 50)))
            cursor = await db.execute(
                f"SELECT data FROM trips WHERE {where} "
                "ORDER BY data::jsonb ->> 'created_at' COLLATE \"C\" DESC, trip_id COLLATE \"C\" DESC LIMIT %s",
                parameters,
            )
            rows = await cursor.fetchall()
        return [Trip.model_validate_json(row["data"]).model_dump(mode="json") for row in rows]

    @staticmethod
    def _require_access(actor: Actor, trip: Trip) -> None:
        if actor.role != Role.ADMIN and trip.driver_username != actor.username:
            raise PermissionError("Рейс недоступен.")
