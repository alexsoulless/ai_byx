from datetime import date
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

from app.access import AccessPolicy, Actor
from app.models import TripFields
from app.repositories import TripRepository

TRIP_SEARCH_PAGE_SIZE = 20


def tool_identity(config: RunnableConfig, access: AccessPolicy) -> tuple[Actor, int, int]:
    """Identity comes from server config injected by LangChain, never tool arguments."""
    values = config.get("configurable", {})
    user_id = values.get("telegram_user_id")
    username = values.get("telegram_username")
    chat_id = values.get("telegram_chat_id")
    message_id = values.get("telegram_message_id")
    if not all(type(value) is int for value in (user_id, chat_id, message_id)):
        raise PermissionError("Отсутствует идентификатор пользователя или сообщения.")
    return access.require(user_id, username), chat_id, message_id


def create_ai_byx_tools(
    trips: TripRepository,
    access: AccessPolicy,
) -> list[BaseTool]:
    @tool
    async def create_trip(fields: TripFields, config: RunnableConfig) -> dict[str, Any]:
        """Создать рейс закреплённого водителя. Неполные данные сохраняй как draft.

        Передавай только сведения пользователя, укажи хотя бы одно известное поле рейса.
        Цена — десятичная сумма в рублях, даты — YYYY-MM-DD.
        Название заказчика ещё не является проверенной карточкой.
        """
        actor, chat_id, message_id = tool_identity(config, access)
        trip = await trips.save(
            actor=actor,
            chat_id=chat_id,
            message_id=message_id,
            fields=fields,
        )
        return {"success": True, "trip": trip.model_dump(mode="json")}

    @tool
    async def update_trip(
        trip_id: str,
        fields: TripFields,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        """Дополнить однозначно выбранный рейс по точному trip_id.

        Передавай только изменяемые поля; null очищает поле. При неоднозначности
        сначала найди рейсы и уточни выбор. Для completed нужна actual_unloading_date.
        """
        actor, chat_id, message_id = tool_identity(config, access)
        trip = await trips.save(
            actor=actor,
            chat_id=chat_id,
            message_id=message_id,
            trip_id=trip_id,
            fields=fields,
        )
        return {"success": True, "trip": trip.model_dump(mode="json")}

    @tool
    async def find_trips(
        config: RunnableConfig,
        trip_id: str | None = None,
        query: str = "",
        date_from: date | None = None,
        date_to: date | None = None,
        cursor: str | None = None,
        document_package_number: int | None = None,
    ) -> dict[str, Any]:
        """Найти доступные рейсы по ID, номеру комплекта документации, маршруту, заказчику или датам.

        document_package_number — точный номер комплекта документации, целое число без знака №.
        Даты YYYY-MM-DD, обе границы включительно. Порядок от новых к старым, до 20 за вызов.
        Если для ответа нужны ещё рейсы и has_more=true, вызови инструмент снова.
        Передай next_cursor в cursor и сохрани исходные фильтры. Покажи пользователю
        запрошенный список или сводку после сбора данных.
        Для уточнения неоднозначного выбора передай пользователю найденные варианты.
        """
        actor, _, _ = tool_identity(config, access)
        found = await trips.find(
            actor=actor,
            trip_id=trip_id,
            document_package_number=document_package_number,
            query=query,
            date_from=date_from,
            date_to=date_to,
            limit=TRIP_SEARCH_PAGE_SIZE + 1,
            after_trip_id=cursor,
        )
        page = found[:TRIP_SEARCH_PAGE_SIZE]
        has_more = len(found) > TRIP_SEARCH_PAGE_SIZE
        return {"trips": page, "has_more": has_more, "next_cursor": page[-1]["trip_id"] if has_more else None}

    return [create_trip, update_trip, find_trips]
