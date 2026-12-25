import asyncio
import logging
from contextlib import suppress

from aiogram import Dispatcher

from app.access import AccessPolicy
from app.bot.connection import create_bot, prepare_bot
from app.bot.handlers import router
from app.bot.replies import ReplyDelivery
from app.config import Settings
from app.llm.agents import create_ai_byx_agent
from app.llm.llm import AgentService, create_chat_model
from app.llm.tools import create_ai_byx_tools
from app.repositories import ConversationRepository, Database, TripRepository
from app.tracing import create_langfuse

logger = logging.getLogger(__name__)


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    settings = Settings()  # pyright: ignore[reportCallIssue]
    model = create_chat_model(settings)
    access = AccessPolicy(settings.driver_telegram_username, settings.admin_telegram_username)
    database = Database(settings.database_url.get_secret_value())
    conversations = ConversationRepository(database, settings.session_timeout_seconds)
    trips = TripRepository(database, access.driver_username)
    await conversations.initialize()
    await trips.initialize()
    langfuse, callback = create_langfuse(settings)
    logger.info("Langfuse tracing enabled")
    bot = create_bot(settings)
    try:
        dispatcher = Dispatcher()
        dispatcher.include_router(router)
        async with database.checkpointer() as checkpointer:
            await prepare_bot(bot)
            agent = create_ai_byx_agent(
                model,
                checkpointer,
                create_ai_byx_tools(trips, access),
                max_model_calls=settings.max_model_calls,
                max_tool_calls=settings.max_tool_calls,
            )
            service = AgentService(
                agent=agent,
                conversations=conversations,
                access=access,
                timezone_name=settings.timezone,
                timeout=settings.request_timeout_seconds,
                max_model_calls=settings.max_model_calls,
                callbacks=[callback],
                langfuse=langfuse,
            )
            reply_delivery = ReplyDelivery(bot, conversations, access)
            reply_retries = asyncio.create_task(reply_delivery.run())
            try:
                await dispatcher.start_polling(
                    bot,
                    llm_service=service,
                    conversations=conversations,
                    access_policy=access,
                    reply_delivery=reply_delivery,
                    langfuse=langfuse,
                    polling_timeout=settings.polling_timeout,
                    close_bot_session=False,
                )
            finally:
                reply_retries.cancel()
                with suppress(asyncio.CancelledError):
                    await reply_retries
    finally:
        await bot.session.close()
        try:
            langfuse.shutdown()
        except Exception:  # noqa: BLE001 - best-effort telemetry flush
            logger.warning("Could not flush Langfuse traces")


def run() -> None:
    asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)


if __name__ == "__main__":
    run()
