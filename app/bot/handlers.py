import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from typing import Any, override

from aiogram import BaseMiddleware, F, Router
from aiogram.enums import ChatType
from aiogram.filters import Command, CommandStart
from aiogram.types import ErrorEvent, Message, ReplyKeyboardRemove, TelegramObject
from aiogram.utils.chat_action import ChatActionSender
from langfuse import Langfuse, propagate_attributes

from app.access import AccessPolicy, Actor, Role
from app.bot.replies import ReplyDelivery
from app.llm.llm import LLMService
from app.repositories import ConversationRepository
from app.tracing import telegram_message_key

logger = logging.getLogger(__name__)
router = Router(name="llm-bot")

PROCESSING_MESSAGE = "Обработка запроса..."
ERROR_MESSAGE = (
    "Не удалось обработать запрос из-за внутренней ошибки. "
    "Перед повтором проверьте рейсы: часть изменений могла сохраниться."
)


class AccessMiddleware(BaseMiddleware):
    def __init__(self) -> None:
        self._locks: dict[int, asyncio.Lock] = {}

    @override
    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if not isinstance(event, Message):
            return None
        received_at = datetime.now(UTC)
        if event.chat.type != ChatType.PRIVATE or event.from_user is None:
            return None
        access: AccessPolicy = data["access_policy"]
        try:
            actor = access.require(event.from_user.id, event.from_user.username)
        except PermissionError:
            return None
        data["actor"] = actor
        data["received_at"] = received_at
        lock = self._locks.setdefault(event.from_user.id, asyncio.Lock())
        async with lock:
            return await handler(event, data)


router.message.outer_middleware(AccessMiddleware())


async def send_error_message(message: Message) -> None:
    """Notify the user without letting a Telegram API failure hide the original error."""
    try:
        await message.answer(ERROR_MESSAGE)
    except Exception:
        logger.exception(
            "Failed to send an error message",
            extra={"telegram_chat_id": message.chat.id},
        )


@router.message(CommandStart())
async def start(
    message: Message,
    conversations: ConversationRepository,
    actor: Actor,
    received_at: datetime,
) -> None:
    session = await conversations.begin_message(
        message.chat.id,
        actor.user_id,
        message.message_id,
        received_at,
        control="start",
    )
    if session is None:
        return
    description = (
        "Ваша роль — администратор. Можно вести рейсы водителя."
        if actor.role == Role.ADMIN
        else "Ваша роль — водитель. Можно создавать, просматривать, уточнять и завершать свои рейсы."
    )
    await message.answer(
        "Здравствуйте! Я помогу вести учёт грузоперевозок. "
        + description
        + " Напишите обычным текстом, например: «Завтра из Кирова в Казань, Ромашка, 45 тысяч»."
        + " Чтобы начать новый диалог, отправьте /reset.",
        reply_markup=ReplyKeyboardRemove(),
    )


@router.message(Command("reset"))
async def reset_history(
    message: Message,
    conversations: ConversationRepository,
    actor: Actor,
    received_at: datetime,
) -> None:
    session = await conversations.begin_message(
        message.chat.id,
        actor.user_id,
        message.message_id,
        received_at,
        control="reset",
    )
    if session is not None:
        await message.answer(
            "Контекст диалога очищен. Рейсы и настройки сохранены.",
            reply_markup=ReplyKeyboardRemove(),
        )


@router.message(F.chat.type == ChatType.PRIVATE, F.text)
async def llm_message(
    message: Message,
    llm_service: LLMService,
    received_at: datetime,
    reply_delivery: ReplyDelivery,
    langfuse: Langfuse | None = None,
) -> None:
    sender = message.from_user
    if message.text is None or sender is None:
        return

    chat_id, message_id = message.chat.id, message.message_id
    trace = (
        langfuse.start_as_current_observation(name="telegram-request", input=message.text)
        if langfuse is not None else nullcontext()
    )
    attributes = (
        propagate_attributes(
            trace_name="ai_byx",
            user_id=str(sender.id),
            metadata={
                "message_id": telegram_message_key(chat_id, message_id),
                "telegram_chat_id": chat_id,
                "telegram_message_id": message_id,
            },
        )
        if langfuse is not None else nullcontext()
    )
    with trace as observation, attributes:
        processing_message: Message | None = None
        try:
            processing_message = await message.answer(PROCESSING_MESSAGE)
        except Exception as error:  # noqa: BLE001 - a status message is optional
            logger.warning(
                "Failed to send the processing message (%s)",
                type(error).__name__,
                extra={"telegram_chat_id": chat_id},
            )

        try:
            bot = message.bot
            if bot is None:
                logger.warning("Bot is unavailable for typing indicator", extra={"telegram_chat_id": chat_id})
                return

            async with ChatActionSender.typing(bot=bot, chat_id=chat_id):
                reply = await llm_service.answer(
                    telegram_chat_id=chat_id,
                    telegram_user_id=sender.id,
                    telegram_username=sender.username,
                    telegram_message_id=message_id,
                    text=message.text,
                    message_time=datetime.fromtimestamp(message.date.timestamp(), UTC),
                    received_at=received_at,
                    message_thread_id=message.message_thread_id if message.is_topic_message else None,
                )
                if observation is not None and reply is not None:
                    observation.update(output=reply.text)
                delivery = (
                    observation.start_as_current_observation(name="telegram-reply-attempt")
                    if observation is not None else nullcontext()
                )
                with delivery:
                    await reply_delivery.send(chat_id, message_id, sender=sender)
        except asyncio.CancelledError:
            if observation is not None:
                observation.update(level="ERROR", status_message="INTERRUPTED")
            raise
        except Exception:
            if observation is not None:
                observation.update(level="ERROR", status_message="PROCESSING_ERROR")
            logger.exception(
                "Failed to process a user message",
                extra={
                    "telegram_user_id": sender.id,
                    "telegram_chat_id": chat_id,
                    "telegram_message_id": message_id,
                },
            )
            await send_error_message(message)
        finally:
            if processing_message is not None:
                try:
                    await processing_message.delete()
                except Exception:
                    logger.warning(
                        "Failed to delete the processing message",
                        exc_info=True,
                        extra={"telegram_chat_id": chat_id},
                    )


@router.message(F.chat.type == ChatType.PRIVATE)
async def unsupported_message(message: Message) -> None:
    await message.answer("Пока я принимаю только текстовые сообщения.")


@router.error()
async def unhandled_error(event: ErrorEvent, access_policy: AccessPolicy) -> bool:
    """Log unexpected handler failures and report them to the user when possible."""
    message = event.update.message
    logger.exception(
        "Unhandled error while processing an update",
        exc_info=event.exception,
        extra={
            "telegram_update_id": event.update.update_id,
            "telegram_chat_id": message.chat.id if message else None,
        },
    )

    if (
        message is not None
        and message.chat.type == ChatType.PRIVATE
        and message.from_user
    ):
        try:
            access_policy.require(message.from_user.id, message.from_user.username)
        except PermissionError:
            return True
        await send_error_message(message)

    return True
