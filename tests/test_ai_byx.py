import asyncio
import hashlib
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import AsyncExitStack, closing
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from aiogram import Bot
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramNetworkError
from aiogram.methods import GetChat, SendMessage
from aiogram.types import Chat, Message, MessageEntity, ReplyKeyboardRemove, User
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_litellm import ChatLiteLLMRouter
from langfuse import Langfuse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from litellm import ServiceUnavailableError
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from psycopg import AsyncConnection, sql
from psycopg.conninfo import make_conninfo
from pydantic import Field, ValidationError

from app.access import AccessPolicy, Actor, Role
from app.bot.formatters import format_llm_reply
from app.bot.handlers import (
    ERROR_MESSAGE,
    PROCESSING_MESSAGE,
    AccessMiddleware,
    llm_message,
    reset_history,
    router,
)
from app.bot.replies import ReplyDelivery
from app.config import Settings
from app.llm.agents import create_ai_byx_agent
from app.llm.llm import AgentService, create_chat_model
from app.llm.prompts import PROMPT_VERSION
from app.llm.tools import create_ai_byx_tools
from app.migrate_sqlite import migrate_sqlite
from app.models import LLMReply, TripFields
from app.repositories import ConversationRepository, Database, TripRepository
from app.tracing import create_langfuse

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")


def setUpModule():
    if os.name == "nt":
        unittest.addModuleCleanup(asyncio.set_event_loop_policy, asyncio.get_event_loop_policy())
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


class PostgreSQLTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        if not TEST_DATABASE_URL:
            self.skipTest("TEST_DATABASE_URL is required for PostgreSQL integration tests")
        self.schema = f"test_{uuid4().hex}"
        async with await AsyncConnection.connect(TEST_DATABASE_URL) as conn:
            await conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        self.addAsyncCleanup(self.drop_schema)
        self.conninfo = make_conninfo(TEST_DATABASE_URL, options=f"-c search_path={self.schema}")

    async def drop_schema(self):
        async with await AsyncConnection.connect(TEST_DATABASE_URL) as conn:
            await conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))


class ScriptedModel(BaseChatModel):
    replies: list[Any] = Field(default_factory=list)
    seen: list[list[BaseMessage]] = Field(default_factory=list)
    delay: float = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-test-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, **kwargs):
        raise NotImplementedError

    async def _agenerate(self, messages, **kwargs):
        self.seen.append(list(messages))
        if self.delay:
            await asyncio.sleep(self.delay)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])


def tool_call(name: str, args: dict, call_id: str = "call-1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


class AiByxTests(PostgreSQLTestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.stack = AsyncExitStack()
        self.addAsyncCleanup(self.stack.aclose)
        self.temp = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.path = Path(self.temp) / "ai_byx.sqlite"
        self.db = Database(self.conninfo)
        self.conversations = ConversationRepository(self.db, 1800)
        await self.db.initialize()
        self.trips = TripRepository(self.db, "test_driver")
        self.access = AccessPolicy("test_driver", "test_admin")
        self.now = datetime(2026, 11, 11, 10, tzinfo=UTC)
        self.model = ScriptedModel()
        self.tools = create_ai_byx_tools(self.trips, self.access)
        self.saver = await self.stack.enter_async_context(self.db.checkpointer())
        self.service = self.make_service()

    def make_service(
        self, *, max_model_calls=6, max_tool_calls=12, timeout=5, model: BaseChatModel | None = None,
        callbacks=(), langfuse=None,
    ):
        agent = create_ai_byx_agent(
            self.model if model is None else model,
            self.saver,
            self.tools,
            max_model_calls=max_model_calls,
            max_tool_calls=max_tool_calls,
        )
        return AgentService(
            agent=agent,
            conversations=self.conversations,
            access=self.access,
            now=lambda: self.now,
            timeout=timeout,
            max_model_calls=max_model_calls,
            callbacks=callbacks,
            langfuse=langfuse,
        )

    async def say(self, text="Сообщение", *, user=101, username="auto", chat=None, message=1):
        return await self.service.answer(
            telegram_chat_id=chat if chat is not None else user,
            telegram_user_id=user,
            telegram_username={101: "test_driver", 202: "test_admin"}.get(user, "stranger")
            if username == "auto"
            else username,
            telegram_message_id=message,
            text=text,
            message_time=self.now,
        )

    async def test_history_and_exact_timeout_boundary(self):
        self.model.replies = [
            AIMessage(content="Какой рейс?"),
            AIMessage(content="Цена?"),
            AIMessage(content="Уточните запрос."),
        ]
        await self.say("Выбери рейс в Казань")
        self.now += timedelta(seconds=1799)
        await self.say("Этот", message=2)
        self.assertEqual([m.type for m in self.model.seen[1]], ["system", "human", "ai", "human"])
        self.now += timedelta(seconds=1800)
        await self.say("Да", message=3)
        self.assertEqual([m.type for m in self.model.seen[2]], ["system", "human"])
        self.assertIn("Да", self.model.seen[2][-1].text)

    async def test_telegram_trace_matches_litellm_session_for_every_model_call(self):
        path = self.path.with_suffix(".yaml")
        path.write_text(
            "model_list:\n"
            "  - model_name: primary\n"
            "    litellm_params:\n"
            "      model: openai/gpt-4o\n"
            "      api_base: http://provider.invalid/v1\n"
            "      api_key: mock-key\n"
            "router_settings: {num_retries: 0}\n",
            encoding="utf-8",
        )
        settings = Settings(
            _env_file=None,
            telegram_bot_token="123:unit-test",
            driver_telegram_username="test_driver",
            admin_telegram_username="test_admin",
            langfuse_public_key=f"pk-lf-{uuid4()}",
            langfuse_secret_key="sk-lf-test",
            litellm_config=path,
            litellm_model="primary",
        )
        exporter = InMemorySpanExporter()
        client = Langfuse(
            public_key=settings.langfuse_public_key.get_secret_value(),
            secret_key="sk-lf-test",
            tracer_provider=TracerProvider(),
            span_exporter=exporter,
        )
        self.addCleanup(client.shutdown)
        with patch("app.tracing.Langfuse", return_value=client):
            _, callback = create_langfuse(settings)
        model = create_chat_model(settings)
        self.assertIsInstance(model, ChatLiteLLMRouter)
        self.service = self.make_service(model=model, callbacks=[callback], langfuse=client)
        requests: list[httpx.Request] = []

        async def send(_client, request: httpx.Request, **_kwargs) -> httpx.Response:
            requests.append(request)
            if json.loads(request.content)["messages"][-1]["content"] == "Проверка сбоя":
                return httpx.Response(503, request=request, json={
                    "error": {"message": "All deployments unavailable", "type": "server_error"},
                })
            message: dict[str, Any] = {"role": "assistant", "content": "ok"}
            finish_reason = "stop"
            if len(requests) == 1:
                message.update(content=None, tool_calls=[{
                    "id": "call-1", "type": "function", "function": {"name": "find_trips", "arguments": "{}"},
                }])
                finish_reason = "tool_calls"
            return httpx.Response(200, request=request, json={
                "model": "primary",
                "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
            })

        bot = Bot(token="123456789:test-token")
        self.addAsyncCleanup(bot.session.close)
        message = Message(
            message_id=1,
            date=self.now,
            chat=Chat(id=101, type=ChatType.PRIVATE),
            from_user=User(id=101, username="test_driver", is_bot=False, first_name="User"),
            text="Найди рейсы",
        ).as_(bot)
        delivery = ReplyDelivery(bot, self.conversations, self.access)
        legacy_session = uuid4().hex
        with (
            patch.object(httpx.AsyncClient, "send", autospec=True, side_effect=send),
            patch.object(bot.session, "make_request", new=AsyncMock(return_value=message)),
            patch.object(model.router, "acompletion", wraps=model.router.acompletion) as completion,
        ):
            with patch.object(
                ConversationRepository, "_new_id", return_value=f"telegram:101:101:{legacy_session}",
            ):
                await llm_message(message, self.service, self.now, delivery, langfuse=client)
            await self.say("Продолжим", message=2)
            await self.say("Другой пользователь", user=202, message=1)
            with self.assertRaisesRegex(ServiceUnavailableError, "All deployments unavailable"):
                await self.say("Проверка сбоя", message=3)
            await self.say("Восстановление", message=4)
            self.now += timedelta(seconds=1800)
            await self.say("По таймауту", message=5)
            await reset_history(
                message.model_copy(update={"message_id": 6, "text": "/reset"}),
                self.conversations,
                self.access.require(101, "test_driver"),
                self.now,
            )
            await self.say("После сброса", message=7)

        client.flush()
        spans = exporter.get_finished_spans()
        turns = {
            json.loads(span.attributes["langfuse.trace.metadata.message_id"]): span
            for span in spans if span.name == "telegram-turn"
        }
        calls_by_message: dict[str, list[int]] = {}
        for request, call in zip(requests, completion.call_args_list, strict=True):
            body = json.loads(request.content)
            metadata = call.kwargs["litellm_metadata"]
            message_id = metadata["message_id"]
            user_id, username = ("202", "test_admin") if message_id == "telegram:202:1" else ("101", "test_driver")
            self.assertEqual(str(request.url), "http://provider.invalid/v1/chat/completions")
            turn = turns[message_id]
            self.assertEqual(turn.attributes["user.id"], user_id)
            self.assertEqual(json.loads(turn.attributes["langfuse.trace.metadata.telegram_username"]), username)
            self.assertEqual(json.loads(turn.attributes["langfuse.trace.metadata.prompt_version"]), PROMPT_VERSION)
            self.assertEqual(metadata["langfuse_trace_id"], f"{turn.context.trace_id:032x}")
            self.assertEqual(metadata["session_id"], turn.attributes["session.id"])
            if message_id == "telegram:101:2":
                self.assertIn("Найди рейсы", [item["content"] for item in body["messages"] if item["role"] == "user"])
            calls_by_message.setdefault(message_id, []).append(metadata["model_call"])
        self.assertEqual(calls_by_message.keys(), turns.keys())
        self.assertEqual(calls_by_message.pop("telegram:101:1"), [1, 2])
        self.assertEqual(set(calls_by_message.pop("telegram:101:3")), {1})
        self.assertTrue(all(calls == [1] for calls in calls_by_message.values()))

        same_session = {turns[f"telegram:101:{i}"].attributes["session.id"] for i in range(1, 5)}
        self.assertEqual(same_session, {legacy_session})
        distinct_messages = ("telegram:101:1", "telegram:202:1", "telegram:101:5", "telegram:101:7")
        self.assertEqual(len({turns[key].attributes["session.id"] for key in distinct_messages}), 4)
        async with self.db.connect() as db:
            cursor = await db.execute("SELECT conversation_id FROM conversation_sessions WHERE chat_id = 101")
            new_thread_id = (await cursor.fetchone())["conversation_id"]
        self.assertEqual(new_thread_id, f"telegram:101:{turns['telegram:101:7'].attributes['session.id']}")
        first_turn = turns["telegram:101:1"]
        self.assertNotEqual(first_turn.context.trace_id, turns["telegram:101:2"].context.trace_id)
        request_span, = [span for span in spans if span.name == "telegram-request"]
        reply_span, = [span for span in spans if span.name == "telegram-reply-attempt"]
        self.assertEqual(first_turn.parent.span_id, request_span.context.span_id)
        self.assertEqual(reply_span.parent.span_id, request_span.context.span_id)
        self.assertEqual(request_span.attributes["session.id"], legacy_session)
        first_trace = [span for span in spans if span.context.trace_id == request_span.context.trace_id]
        self.assertLessEqual(
            {"load-conversation-history", "find_trips", "save-reply"}, {span.name for span in first_trace},
        )
        generations = [
            span for span in first_trace if span.attributes.get("langfuse.observation.type") == "generation"
        ]
        self.assertCountEqual(
            [json.loads(span.attributes["langfuse.observation.metadata.model_call"]) for span in generations], [1, 2],
        )
        self.assertEqual(
            {json.loads(span.attributes["langfuse.observation.metadata.thread_id"]) for span in generations},
            {f"telegram:101:{legacy_session}"},
        )
        failed_turn = turns["telegram:101:3"]
        self.assertEqual(failed_turn.attributes["langfuse.observation.level"], "ERROR")
        self.assertEqual(failed_turn.attributes["langfuse.observation.status_message"], "LLM_ERROR")
        self.assertNotEqual(first_turn.attributes.get("langfuse.observation.level"), "ERROR")

    async def test_restart_preserves_live_history_but_expires_old_history(self):
        self.model.replies = [
            AIMessage(content="Первый"),
            AIMessage(content="Второй"),
            AIMessage(content="Третий"),
        ]
        await self.say("Первый запрос")
        await self.saver.conn.close()
        self.saver = await self.stack.enter_async_context(Database(self.conninfo).checkpointer())
        self.conversations = ConversationRepository(Database(self.conninfo), 9999)
        self.service = self.make_service()
        self.now += timedelta(seconds=60)
        await self.say("Продолжим", message=2)
        self.assertEqual(len(self.model.seen[-1]), 4)
        self.now += timedelta(seconds=1800)
        self.service = self.make_service()
        await self.say("Снова", message=3)
        self.assertEqual(len(self.model.seen[-1]), 2)

    async def test_context_is_isolated_by_user_and_chat(self):
        self.model.replies = [AIMessage(content="Ответ") for _ in range(3)]
        await self.say("Секрет водителя")
        await self.say("Администратор", user=202)
        await self.say("Другой чат", chat=303)
        self.assertEqual([len(messages) for messages in self.model.seen], [2, 2, 2])
        self.assertIn("роль=admin", self.model.seen[1][0].text)
        self.assertIn("13:00:00+03:00", self.model.seen[0][0].text)

    async def test_unknown_user_never_reaches_llm_or_database(self):
        with self.assertRaises(PermissionError):
            await self.say(user=999)
        self.assertEqual(self.model.seen, [])
        async with self.db.connect() as db:
            cursor = await db.execute("SELECT COUNT(*) AS count FROM processed_messages")
            self.assertEqual((await cursor.fetchone())["count"], 0)

    async def test_access_uses_current_username_instead_of_cached_numeric_id(self):
        self.model.replies = [AIMessage(content="Ответ")]
        await self.say("Разрешённое имя", user=303, username="@TEST_DRIVER")
        self.assertIn("роль=driver", self.model.seen[-1][0].text)
        calls = len(self.model.seen)
        for username in (None, "stranger", "test_driver_extra"):
            with self.assertRaises(PermissionError):
                await self.say(user=101, username=username, message=2)
        self.assertEqual(len(self.model.seen), calls)

    async def test_admin_can_create_trip_before_driver_first_message(self):
        self.model.replies = [
            tool_call("create_trip", {"fields": {"cargo": "  Пиломатериалы  "}}),
            AIMessage(content="Рейс создан"),
        ]
        await self.say("Создай рейс водителю, груз — пиломатериалы", user=202)
        driver = self.access.require(404, "test_driver")
        found = await self.trips.find(actor=driver)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["driver_username"], "test_driver")
        self.assertIsNone(found[0]["driver_user_id"])
        self.assertEqual(found[0]["cargo"], "Пиломатериалы")
        updated = await self.trips.save(
            actor=driver,
            chat_id=404,
            message_id=1,
            trip_id=found[0]["trip_id"],
            fields=TripFields(price="45000"),
        )
        self.assertEqual(updated.driver_user_id, 404)
        self.assertEqual(updated.cargo, "Пиломатериалы")

    async def test_legacy_id_database_migration_preserves_trip_and_idempotency(self):
        path = Path(self.temp) / "legacy.sqlite"
        fields = TripFields(destination="Казань", price="45000", vat_terms="без НДС")
        legacy = fields.model_dump(mode="json", exclude={"cargo"})
        legacy.update(currency="RUB", payment_terms=None, payment_due_from=None)
        identity = json.dumps([101, 101, 1, "create_trip", None, legacy], sort_keys=True, ensure_ascii=False)
        operation_key = hashlib.sha256(identity.encode()).hexdigest()
        legacy.update(
            trip_id="TR-OLD",
            driver_user_id=101,
            created_at=self.now.isoformat(),
            updated_at=self.now.isoformat(),
        )
        earlier = {
            **legacy,
            "trip_id": "TR-EARLIER",
            "created_at": (self.now - timedelta(days=1)).isoformat(),
            "payment_terms": "10 дней",
            "payment_due_from": "выгрузка",
        }
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE trips (trip_id TEXT PRIMARY KEY, driver_user_id INTEGER NOT NULL, data TEXT NOT NULL)"
            )
            db.execute("INSERT INTO trips VALUES (?, ?, ?)", ("TR-OLD", 101, json.dumps(legacy)))
            db.execute("INSERT INTO trips VALUES (?, ?, ?)", ("TR-EARLIER", 101, json.dumps(earlier)))
            db.execute("CREATE TABLE operations (operation_key TEXT PRIMARY KEY, result TEXT NOT NULL)")
            db.execute("INSERT INTO operations VALUES (?, ?)", (operation_key, json.dumps(legacy)))
        await migrate_sqlite(path, self.db, driver_username="@TEST_DRIVER")
        trips = self.trips
        driver = self.access.require(101, "test_driver")
        found = await trips.find(actor=driver)
        self.assertEqual(found[0]["trip_id"], "TR-OLD")
        self.assertEqual(found[0]["driver_user_id"], 101)
        self.assertEqual(found[0]["driver_username"], "test_driver")
        self.assertEqual(found[0]["price"], "45000.00")
        self.assertEqual(found[0]["vat_terms"], "без НДС")
        self.assertIsNone(found[0]["cargo"])
        self.assertTrue({"currency", "payment_terms", "payment_due_from"}.isdisjoint(found[1]))
        self.assertEqual([trip["document_package_number"] for trip in found], [2, 1])
        async with self.db.connect() as db:
            cursor = await db.execute("SELECT result FROM operations")
            result = json.loads((await cursor.fetchone())["result"])
            self.assertEqual(result["driver_username"], "test_driver")
            self.assertEqual(result["document_package_number"], 2)
        replay = await trips.save(actor=driver, chat_id=101, message_id=1, fields=fields)
        self.assertEqual(replay.model_dump(mode="json"), found[0])
        await trips.save(
            actor=driver, chat_id=101, message_id=2, fields=TripFields(comment="Уточнён"), trip_id="TR-EARLIER",
        )
        async with self.db.connect() as db:
            cursor = await db.execute("SELECT old_value FROM audit_log")
            archived = json.loads((await cursor.fetchone())["old_value"])
            self.assertEqual(archived["payment_terms"], "10 дней")
            self.assertEqual(archived["payment_due_from"], "выгрузка")
        changed = TripRepository(Database(self.conninfo), "another_driver")
        self.assertEqual(await changed.find(actor=Actor(303, Role.DRIVER, "another_driver")), [])
        admin = self.access.require(202, "test_admin")
        self.assertEqual([trip["document_package_number"] for trip in await changed.find(actor=admin)], [2, 1])
        created = await changed.save(actor=admin, chat_id=202, message_id=1, fields=TripFields(origin="Киров"))
        self.assertEqual(created.document_package_number, 3)

    async def test_checkpoint_migration_preserves_parent_values_and_pending_writes(self):
        sqlite_path = Path(self.temp) / "checkpoint-source.sqlite"
        thread_id = f"migration-{uuid4().hex}"
        async with AsyncSqliteSaver.from_conn_string(str(sqlite_path)) as source_saver:
            await source_saver.setup()
            config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": "subgraph"}}
            checkpoint = {
                "v": 4,
                "id": "001",
                "ts": self.now.isoformat(),
                "channel_values": {"messages": ["parent-value"], "custom": {"ok": True}},
                "channel_versions": {"messages": "1", "custom": "1"},
                "versions_seen": {},
                "pending_sends": [],
            }
            parent_config = await source_saver.aput(
                config, checkpoint, {"source": "test"}, checkpoint["channel_versions"],
            )
            child = {
                **checkpoint,
                "id": "002",
                "channel_values": {"messages": ["child-value"], "custom": {"ok": True}},
                "channel_versions": {"messages": "2", "custom": "1"},
            }
            child_config = await source_saver.aput(parent_config, child, {"source": "test"}, {"messages": "2"})
            await source_saver.aput_writes(parent_config, [("messages", "pending-value")], "pending-task")
            expected_parent = await source_saver.aget_tuple(parent_config)
            expected_child = await source_saver.aget_tuple(child_config)

        counts = await migrate_sqlite(sqlite_path, self.db, driver_username="test_driver")
        self.assertEqual(counts, {"checkpoints": 2, "checkpoint_writes": 1})
        parent = await self.saver.aget_tuple(parent_config)
        latest = await self.saver.aget_tuple(config)
        self.assertEqual(parent.checkpoint["channel_values"], expected_parent.checkpoint["channel_values"])
        self.assertEqual(parent.pending_writes, expected_parent.pending_writes)
        self.assertEqual(latest.config, expected_child.config)
        self.assertEqual(latest.parent_config, parent_config)
        self.assertEqual(latest.checkpoint["channel_values"], expected_child.checkpoint["channel_values"])
        with self.assertRaisesRegex(RuntimeError, "не пуста"):
            await migrate_sqlite(sqlite_path, self.db, driver_username="test_driver")

    async def test_interrupted_delivery_starts_fresh_context_without_replaying(self):
        old = await self.conversations.begin_message(101, 101, 1, self.now)
        restarted = ConversationRepository(Database(self.conninfo))
        self.assertIsNone(await restarted.begin_message(101, 101, 1, self.now))
        current = await restarted.begin_message(101, 101, 2, self.now + timedelta(seconds=1))
        self.assertTrue(current.is_new)
        self.assertNotEqual(current.conversation_id, old.conversation_id)

    async def send_session_control(self, text, *, user=101, message=1):
        bot = Bot(token="123456789:test-token")
        self.addAsyncCleanup(bot.session.close)
        chat = Chat(id=user, type=ChatType.PRIVATE)
        event = Message(
            message_id=message,
            date=self.now,
            chat=chat,
            from_user=User(
                id=user, username={101: "test_driver", 202: "test_admin"}[user],
                is_bot=False, first_name="User",
            ),
            text=text,
            entities=[MessageEntity(type="bot_command", offset=0, length=len(text))] if text.startswith("/") else None,
        ).as_(bot)
        with (
            patch.object(bot.session, "make_request", new=AsyncMock(return_value=event)) as send,
            patch.object(self.service, "answer", new=AsyncMock()) as llm_answer,
        ):
            await router.propagate_event(
                "message", event, bot=bot, llm_service=self.service,
                conversations=self.conversations, access_policy=self.access,
            )
        llm_answer.assert_not_awaited()
        return [call.args[1] for call in send.await_args_list]

    async def test_start_removes_session_keyboard_for_driver_and_admin(self):
        for user in (101, 202):
            with self.subTest(user=user):
                menu, = await self.send_session_control("/start", user=user)
                self.assertIsInstance(menu.reply_markup, ReplyKeyboardRemove)
                self.assertIn("/reset", menu.text)

    async def test_agent_has_no_session_tools(self):
        self.assertEqual({tool.name for tool in self.tools}, {"create_trip", "update_trip", "find_trips"})

    async def test_bot_completion_does_not_refresh_activity(self):
        async def tick(*args, **kwargs):
            self.now += timedelta(seconds=1800)
            return AIMessage(content="Долгий ответ")

        self.model.replies = [AIMessage(content="Новый ответ")]
        with patch.object(ScriptedModel, "ainvoke", new=AsyncMock(side_effect=tick)):
            await self.say()
        await self.say(message=2)
        self.assertEqual(len(self.model.seen[-1]), 2)

    async def test_duplicate_delivery_is_ignored_across_restart(self):
        self.model.replies = [
            tool_call("create_trip", {"fields": {"destination": "Казань"}}),
            AIMessage(content="Записал"),
        ]
        await self.say()
        self.service = self.make_service()
        self.assertIsNone(await self.say())
        self.assertEqual(len(self.model.seen), 2)
        self.assertEqual(len(await self.trips.find(actor=self.access.require(101, "test_driver"))), 1)

    async def test_telegram_status_send_failure_does_not_drop_trip_request(self):
        bot = Bot(token="123456789:test-token")
        self.addAsyncCleanup(bot.session.close)
        message = Message(
            message_id=1,
            date=self.now,
            chat=Chat(id=101, type=ChatType.PRIVATE),
            from_user=User(id=101, username="test_driver", is_bot=False, first_name="User"),
            text="Рейс в Казань",
        ).as_(bot)
        self.model.replies = [
            tool_call("create_trip", {"fields": {"destination": "Казань"}}),
            AIMessage(content="Рейс записан"),
        ]
        sent = []

        async def make_request(bot, method, timeout=None):
            if isinstance(method, SendMessage):
                if method.text == PROCESSING_MESSAGE:
                    raise TelegramNetworkError(method=method, message="Request timeout")
                sent.append(method.text)
                return message.model_copy(update={"text": method.text})
            return True

        with (
            patch.object(bot.session, "make_request", side_effect=make_request),
            self.assertLogs("app.bot.handlers", level="WARNING"),
        ):
            await llm_message(message, self.service, self.now, ReplyDelivery(bot, self.conversations, self.access))

        trips = await self.trips.find(actor=self.access.require(101, "test_driver"))
        self.assertEqual([trip["destination"] for trip in trips], ["Казань"])
        self.assertEqual(len(sent), 1)
        self.assertIn("Рейс записан", sent[0])

    async def assert_telegram_reply_recovery(self, *, recover_on_restart: bool):
        bot = Bot(token="123456789:test-token")
        self.addAsyncCleanup(bot.session.close)
        message = Message(
            message_id=1,
            date=self.now,
            chat=Chat(id=101, type=ChatType.PRIVATE, username="test_driver"),
            from_user=User(id=101, username="test_driver", is_bot=False, first_name="User"),
            text="Рейс в Казань",
            is_topic_message=True,
            message_thread_id=7,
        ).as_(bot)
        self.model.replies = [
            tool_call("create_trip", {"fields": {"destination": "Казань"}}),
            AIMessage(content="Рейс записан\n" + "🚚 Казань\n" * 600),
        ]
        attempts = []
        sent = []

        async def make_request(bot, method, timeout=None):
            if isinstance(method, GetChat):
                return message.chat
            if isinstance(method, SendMessage):
                if method.text != PROCESSING_MESSAGE:
                    attempts.append(method.text)
                    if len(attempts) == 2:
                        raise TelegramNetworkError(method=method, message="Request timeout")
                    self.assertEqual(method.message_thread_id, 7)
                    self.assertEqual(method.reply_parameters.message_id, message.message_id)
                    sent.append(method.text)
                return message.model_copy(update={"text": method.text})
            return True

        delivery = ReplyDelivery(bot, self.conversations, self.access)
        with patch.object(bot.session, "make_request", side_effect=make_request):
            with self.assertLogs("app.bot.replies", level="WARNING"):
                await llm_message(message, self.service, self.now, delivery)
            if recover_on_restart:
                self.conversations = ConversationRepository(Database(self.conninfo))
                await self.conversations.initialize()
                self.service = self.make_service()
                delivery = ReplyDelivery(bot, self.conversations, self.access)

            pending = await self.conversations.get_due_reply(101, message.message_id)
            self.assertEqual(pending.next_chunk, 1)
            expected = [chunk.text for chunk in format_llm_reply(pending.reply)]
            self.assertEqual(sent, expected[:1])
            if recover_on_restart:
                await delivery.retry_pending()
            else:
                await llm_message(message, self.service, self.now, delivery)
            await llm_message(message, self.service, self.now, delivery)

        self.assertEqual(sent, expected)
        self.assertEqual(attempts, [expected[0], expected[1], *expected[1:]])
        self.assertIsNone(await self.conversations.get_due_reply(101, message.message_id))
        trips = await self.trips.find(actor=self.access.require(101, "test_driver"))
        self.assertEqual(len(trips), 1)
        self.assertEqual(len(self.model.seen), 2)

    async def test_telegram_redelivery_resumes_the_reply_without_reprocessing_the_trip(self):
        await self.assert_telegram_reply_recovery(recover_on_restart=False)

    async def test_telegram_retries_unsent_reply_chunks_after_restart_without_redelivery(self):
        await self.assert_telegram_reply_recovery(recover_on_restart=True)

    async def test_repeated_mutation_tool_call_is_transactionally_deduplicated(self):
        self.model.replies = [
            tool_call("create_trip", {"fields": {"price": "45000.00"}}),
            tool_call("create_trip", {"fields": {"price": "45000.00"}}, "call-2"),
            AIMessage(content="Создан"),
        ]
        await self.say()
        found = await self.trips.find(actor=self.access.require(101, "test_driver"))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["price"], "45000.00")
        self.assertEqual(found[0]["document_package_number"], 1)

    async def test_parallel_trip_creations_share_one_document_package_sequence(self):
        driver = self.access.require(101, "test_driver")
        admin = self.access.require(202, "test_admin")
        other = TripRepository(Database(self.conninfo), "test_driver")
        await self.trips.initialize()
        await other.initialize()
        fields = TripFields(destination="Казань")
        first, second, replay = await asyncio.gather(
            self.trips.save(actor=driver, chat_id=101, message_id=1, fields=fields),
            other.save(actor=admin, chat_id=202, message_id=1, fields=fields),
            other.save(actor=driver, chat_id=101, message_id=1, fields=fields),
        )
        self.assertEqual(first, replay)
        self.assertEqual({first.document_package_number, second.document_package_number}, {1, 2})

        updated = await other.save(
            actor=admin, chat_id=202, message_id=2, fields=TripFields(status="cancelled"), trip_id=first.trip_id,
        )
        self.assertEqual(updated.document_package_number, first.document_package_number)
        third = await self.trips.save(actor=driver, chat_id=101, message_id=2, fields=fields)
        self.assertEqual(third.document_package_number, 3)

    async def test_document_package_sequence_continues_existing_postgres_numbers(self):
        driver = self.access.require(101, "test_driver")
        fields = TripFields(destination="Казань")
        legacy = fields.model_dump(mode="json", exclude={"cargo"}) | {
            "trip_id": "TR-OLD",
            "document_package_number": 40,
            "driver_username": driver.username,
            "driver_user_id": driver.user_id,
            "created_at": self.now.isoformat(),
            "updated_at": self.now.isoformat(),
        }
        async with self.db.connect() as db:
            await db.execute("DROP SEQUENCE trips_document_package_number_seq")
            await db.execute(
                "INSERT INTO trips (trip_id, driver_user_id, driver_username, data) VALUES (%s, %s, %s, %s)",
                ("TR-OLD", driver.user_id, driver.username, json.dumps(legacy)),
            )

        upgraded = TripRepository(Database(self.conninfo), driver.username)
        found, = await upgraded.find(actor=driver)
        self.assertEqual(found["document_package_number"], 40)
        created = await upgraded.save(actor=driver, chat_id=101, message_id=1, fields=fields)
        self.assertEqual(created.document_package_number, 41)

        async with self.db.connect() as db:
            await db.execute("DELETE FROM trips WHERE trip_id = %s", (created.trip_id,))
        restarted = TripRepository(Database(self.conninfo), driver.username)
        next_trip = await restarted.save(actor=driver, chat_id=101, message_id=2, fields=fields)
        self.assertEqual(next_trip.document_package_number, 42)

    async def test_reset_command_clears_history_and_keeps_trips(self):
        driver = self.access.require(101, "test_driver")
        await self.trips.save(
            actor=driver, chat_id=101, message_id=99, fields=TripFields(destination="Казань"),
        )
        self.model.replies = [AIMessage(content="Старый диалог"), AIMessage(content="Новый диалог")]
        await self.say("Старый запрос")
        reply, = await self.send_session_control("/reset", message=2)
        self.assertIn("очищен", reply.text)
        self.assertIsInstance(reply.reply_markup, ReplyKeyboardRemove)
        await self.say(message=3)
        self.assertEqual([m.type for m in self.model.seen[-1]], ["system", "human"])
        self.assertEqual(len(await self.trips.find(actor=driver)), 1)
        self.assertEqual(await self.send_session_control("/reset", message=2), [])

    async def test_failed_llm_does_not_lose_committed_trip_or_resume_pending_tools(self):
        self.model.replies = [
            AIMessage(content="Готов к работе"),
            tool_call("create_trip", {"fields": {"destination": "Казань"}}),
            RuntimeError("LLM unavailable"),
            TimeoutError(),
            AIMessage(content="Проверю"),
            AIMessage(content="Продолжаем"),
        ]
        await self.say("Начнём")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            await self.say("Добавь рейс в Казань", message=2)
        self.assertIsNone(await self.say(message=2))
        with self.assertRaises(TimeoutError):
            await self.say("Рейс записан?", message=3)
        self.conversations = ConversationRepository(Database(self.conninfo))
        self.service = self.make_service()
        await self.say("Проверь рейс", message=4)
        _, opening, answer, first, error, second, timeout, latest = self.model.seen[-1]
        self.assertEqual([m.text for m in (opening, answer, first, second, latest)], [
            "Начнём", "Готов к работе", "Добавь рейс в Казань", "Рейс записан?", "Проверь рейс",
        ])
        self.assertIn("LLM не ответила", error.text)
        self.assertIn("LLM_ERROR", error.text)
        self.assertNotIn("LLM unavailable", error.text)
        self.assertIn("TIMEOUT", timeout.text)
        self.assertFalse(any(isinstance(m, AIMessage) and m.tool_calls for m in self.model.seen[-1]))
        await self.say("Что дальше?", message=5)
        self.assertEqual(self.model.seen[-1].count(first), 1)
        self.assertEqual(self.model.seen[-1].count(timeout), 1)
        self.assertEqual(len(await self.trips.find(actor=self.access.require(101, "test_driver"))), 1)

    async def test_interrupted_first_turn_is_recovered_after_restart(self):
        self.model.replies = [RuntimeError("LLM unavailable"), AIMessage(content="Продолжаем")]
        # Leave the claim in processing, as when the process exits during inference.
        with patch.object(self.conversations, "fail_message", new=AsyncMock()), self.assertRaises(RuntimeError):
            await self.say("Первый запрос")
        self.conversations = ConversationRepository(Database(self.conninfo))
        self.service = self.make_service()
        self.assertIsNone(await self.say())
        await self.say("Продолжим", message=2)
        _, first, interruption, latest = self.model.seen[-1]
        self.assertEqual(first.text, "Первый запрос")
        self.assertIn("INTERRUPTED", interruption.text)
        self.assertEqual(latest.text, "Продолжим")

    async def test_unanswered_turns_stay_in_their_original_session(self):
        for user, reset in ((101, True), (202, False)):
            with self.subTest(reset=reset):
                self.model.replies = [RuntimeError("LLM unavailable"), AIMessage(content="Новый диалог")]
                with self.assertRaises(RuntimeError):
                    await self.say("Прерванный запрос", user=user)
                if reset:
                    await self.send_session_control("/reset", user=user, message=2)
                else:
                    self.now += timedelta(seconds=1800)
                await self.say("Новый запрос", user=user, message=3)
                self.assertEqual([m.type for m in self.model.seen[-1]], ["system", "human"])

    async def test_telegram_sends_generic_error_when_model_fails(self):
        bot = Bot(token="123456789:test-token")
        self.addAsyncCleanup(bot.session.close)
        message = Message(
            message_id=1,
            date=self.now,
            chat=Chat(id=101, type=ChatType.PRIVATE),
            from_user=User(id=101, username="test_driver", is_bot=False, first_name="User"),
            text="Рейс в Казань",
        ).as_(bot)
        self.model.replies = [RuntimeError("internal provider error")]
        with (
            patch.object(bot.session, "make_request", return_value=message) as send,
            self.assertLogs("app.bot.handlers", level="ERROR"),
        ):
            await llm_message(message, self.service, self.now, ReplyDelivery(bot, self.conversations, self.access))
        texts = [call.args[1].text for call in send.await_args_list if isinstance(call.args[1], SendMessage)]
        self.assertEqual(texts, [PROCESSING_MESSAGE, ERROR_MESSAGE])

    async def test_model_and_tool_limits_and_deadline(self):
        self.service = self.make_service(max_model_calls=1)
        self.model.replies = [tool_call("find_trips", {})]
        with self.assertRaisesRegex(RuntimeError, "лимит обращений"):
            await self.say()
        self.service = self.make_service(max_tool_calls=1)
        calls = tool_call("find_trips", {})
        calls.tool_calls.append({"name": "find_trips", "args": {}, "id": "call-2"})
        self.model.replies = [calls]
        with self.assertRaisesRegex(RuntimeError, "лимит действий"):
            await self.say(message=2)
        self.service = self.make_service(timeout=0.05)
        self.model.delay = 0.2
        self.model.replies = [AIMessage(content="Поздно")]
        with self.assertRaises(TimeoutError):
            await self.say(message=3)

    async def test_followup_updates_only_supplied_fields_and_searches_unicode(self):
        trip = await self.trips.save(
            actor=self.access.require(101, "test_driver"),
            chat_id=101,
            message_id=1,
            fields=TripFields(
                origin="Киров",
                destination="Казань",
                price="45000.00",
                planned_loading_date=date(2026, 11, 12),
            ),
        )
        self.model.replies = [
            tool_call("update_trip", {"trip_id": trip.trip_id, "fields": {"price": "48000", "cargo": "Мебель"}}),
            AIMessage(content="Исправил"),
        ]
        await self.say("Цена 48 тысяч, груз — мебель", message=2)
        found = await self.trips.find(
            actor=self.access.require(101, "test_driver"),
            query="КАЗАНЬ",
            date_from=date(2026, 11, 12),
            date_to=date(2026, 11, 12),
        )
        self.assertEqual(found[0]["price"], "48000.00")
        self.assertEqual(found[0]["origin"], "Киров")
        self.assertEqual(found[0]["cargo"], "Мебель")

    async def test_agent_finds_trip_by_exact_document_package_number(self):
        actor = self.access.require(101, "test_driver")
        fields = TripFields(destination="Казань")
        trip = await self.trips.save(actor=actor, chat_id=101, message_id=1, fields=fields)
        await self.trips.save(actor=actor, chat_id=101, message_id=2, fields=fields)
        number = trip.document_package_number
        self.model.replies = [
            tool_call("find_trips", {"document_package_number": number}),
            AIMessage(content="Рейс в Казань найден."),
        ]
        await self.say(f"Покажи рейс с комплектом документации №{number}", message=3)
        result = json.loads(next(message.text for message in self.model.seen[-1] if message.type == "tool"))
        self.assertEqual(result, {
            "trips": [trip.model_dump(mode="json")], "has_more": False, "next_cursor": None,
        })
        self.assertEqual(await self.trips.find(actor=actor, document_package_number=number * 10), [])

    async def test_trip_search_continues_with_the_same_filters_after_a_new_trip(self):
        actor = self.access.require(101, "test_driver")
        search = next(tool for tool in self.tools if tool.name == "find_trips")
        config = {"configurable": {
            "telegram_user_id": actor.user_id,
            "telegram_username": actor.username,
            "telegram_chat_id": 101,
            "telegram_message_id": 100,
        }}
        loading_date = self.now.date()
        filters = {"query": "КАЗАНЬ", "date_from": loading_date.isoformat(), "date_to": loading_date.isoformat()}
        fields = TripFields(destination="Казань", planned_loading_date=loading_date)

        with patch("app.repositories.trips.datetime", wraps=datetime) as clock:
            clock.now.return_value = self.now
            matches = [
                await self.trips.save(actor=actor, chat_id=101, message_id=message_id, fields=fields)
                for message_id in range(1, 22)
            ]
            clock.now.return_value = self.now - timedelta(seconds=1)
            await self.trips.save(
                actor=actor, chat_id=101, message_id=22,
                fields=fields.model_copy(update={"planned_loading_date": loading_date - timedelta(days=1)}),
            )
            first = await search.ainvoke(filters, config=config)

            clock.now.return_value = self.now + timedelta(seconds=1)
            await self.trips.save(actor=actor, chat_id=101, message_id=23, fields=fields)
            second = await search.ainvoke({**filters, "cursor": first["next_cursor"]}, config=config)

        self.assertEqual(len(first["trips"]), 20)
        self.assertTrue(first["has_more"])
        self.assertEqual(first["next_cursor"], first["trips"][-1]["trip_id"])
        self.assertEqual(len(second["trips"]), 1)
        self.assertFalse(second["has_more"])
        self.assertIsNone(second["next_cursor"])
        found_ids = [trip["trip_id"] for trip in first["trips"] + second["trips"]]
        self.assertEqual(found_ids, sorted((trip.trip_id for trip in matches), reverse=True))

    async def test_agent_can_read_multiple_search_pages_before_replying(self):
        actor = self.access.require(101, "test_driver")
        loading_date = self.now.date()
        fields = TripFields(destination="Казань", planned_loading_date=loading_date)
        trips = [
            await self.trips.save(actor=actor, chat_id=101, message_id=number, fields=fields)
            for number in range(1, 22)
        ]
        ordered = sorted(trips, key=lambda trip: (trip.created_at, trip.trip_id), reverse=True)
        filters = {"query": "Казань", "date_from": loading_date.isoformat(), "date_to": loading_date.isoformat()}
        self.model.replies = [
            tool_call("find_trips", filters, call_id="search-first"),
            tool_call("find_trips", {**filters, "cursor": ordered[19].trip_id}, call_id="search-rest"),
            AIMessage(content="Найден 21 рейс в Казань."),
        ]

        reply = await self.say("Сколько всего рейсов в Казань за этот день?")
        pages = [json.loads(message.text) for message in self.model.seen[-1] if message.type == "tool"]
        self.assertEqual([[trip["trip_id"] for trip in page["trips"]] for page in pages], [
            [trip.trip_id for trip in ordered[:20]], [ordered[-1].trip_id],
        ])
        self.assertEqual(reply.text, "Найден 21 рейс в Казань.")

        self.model.replies = [
            tool_call("find_trips", filters, call_id="search-latest"),
            AIMessage(content=f"Последний рейс — {ordered[0].trip_id}."),
        ]
        reply = await self.say("Покажи только последний рейс", message=2)
        self.assertEqual(len(self.model.seen), 5)
        self.assertEqual(reply.text, f"Последний рейс — {ordered[0].trip_id}.")

    async def test_trip_tools_reject_blank_ids_and_empty_drafts(self):
        invalid_calls = [
            ("update_trip", {"trip_id": "", "fields": {"price": "120.00"}}),
            ("update_trip", {"trip_id": "  ", "fields": {"price": "120.00"}}),
            ("create_trip", {"fields": {}}),
            ("create_trip", {"fields": {"origin": None}}),
            ("create_trip", {"fields": {"comment": "  "}}),
            ("create_trip", {"fields": {"status": "draft"}}),
            ("create_trip", {"fields": {"destination": "Казань", "currency": "RUB"}}),
            ("create_trip", {"fields": {"destination": "Казань", "payment_terms": "10 дней"}}),
            ("create_trip", {"fields": {"destination": "Казань", "payment_due_from": "выгрузка"}}),
            ("create_trip", {"fields": {"cargo": "  "}}),
            ("create_trip", {"fields": {"cargo": "Мебель", "document_package_number": 99}}),
        ]
        self.model.replies = [
            AIMessage(content="", tool_calls=[
                {"name": name, "args": args, "id": f"invalid-{index}"}
                for index, (name, args) in enumerate(invalid_calls)
            ]),
            AIMessage(content="Уточните данные рейса"),
        ]
        await self.say()

        results = [json.loads(message.text) for message in self.model.seen[-1] if message.type == "tool"]
        self.assertEqual(len(results), len(invalid_calls))
        self.assertTrue(all(result["success"] is False for result in results))
        actor = self.access.require(101, "test_driver")
        self.assertEqual(await self.trips.find(actor=actor), [])

        trip = await self.trips.save(actor=actor, chat_id=101, message_id=2, fields=TripFields(price="0"))
        self.assertEqual(trip.model_dump(mode="json")["price"], "0.00")

    async def test_record_access_and_validation_are_enforced_in_code(self):
        trip = await self.trips.save(
            actor=self.access.require(101, "test_driver"),
            chat_id=101,
            message_id=1,
            fields=TripFields(destination="Казань"),
        )
        outsider = Actor(303, Role.DRIVER, "other_driver")
        self.assertEqual(await self.trips.find(actor=outsider), [])
        self.assertEqual(
            await self.trips.find(actor=outsider, document_package_number=trip.document_package_number), [],
        )
        with self.assertRaises(PermissionError):
            await self.trips.save(
                actor=outsider, chat_id=303, message_id=1, trip_id=trip.trip_id, fields=TripFields(price="1")
            )
        with self.assertRaises(ValidationError):
            await self.trips.save(
                actor=self.access.require(101, "test_driver"),
                chat_id=101,
                message_id=2,
                trip_id=trip.trip_id,
                fields=TripFields(status="completed"),
            )
        self.assertEqual(
            (await self.trips.find(actor=self.access.require(101, "test_driver")))[0]["status"], "draft"
        )
        with self.assertRaises(ValidationError):
            TripFields(price="0.001")

    async def test_same_user_messages_are_processed_in_sequence(self):
        self.model.delay = 0.02
        self.model.replies = [AIMessage(content="Первый ответ"), AIMessage(content="Второй ответ")]
        await asyncio.gather(self.say("Первый", message=1), self.say("Второй", message=2))
        self.assertEqual([m.text for m in self.model.seen[-1][1:]], ["Первый", "Первый ответ", "Второй"])


class BoundaryTests(unittest.IsolatedAsyncioTestCase):
    def test_username_normalization_and_duplicate_rejection(self):
        access = AccessPolicy(" @Test_Driver ", "TEST_ADMIN")
        self.assertEqual(access.require(101, "test_driver").role, Role.DRIVER)
        self.assertEqual(access.require(303, "@TEST_ADMIN").role, Role.ADMIN)
        with self.assertRaises(ValueError):
            AccessPolicy("test_driver", "@TEST_DRIVER")

    async def test_telegram_rejects_missing_username_and_display_name_or_text_spoofing(self):
        handler = AsyncMock()
        middleware = AccessMiddleware()
        for username in (None, "stranger", "test_driver_extra"):
            event = Message(
                message_id=1,
                date=datetime.now(UTC),
                chat=Chat(id=101, type=ChatType.PRIVATE),
                from_user=User(id=101, username=username, is_bot=False, first_name="test_admin"),
                text="@test_admin",
            )
            await middleware(handler, event, {"access_policy": AccessPolicy("test_driver", "test_admin")})
        handler.assert_not_awaited()

    async def test_telegram_preserves_arrival_order_before_sending_processing_messages(self):
        middleware = AccessMiddleware()
        seen = []

        async def handler(event, data):
            if event.message_id == 1:
                await asyncio.sleep(0.02)
            seen.append(event.message_id)
            self.assertIsInstance(data["received_at"], datetime)

        def event(message_id):
            return Message(
                message_id=message_id,
                date=datetime.now(UTC),
                chat=Chat(id=101, type=ChatType.PRIVATE),
                from_user=User(id=101, username="test_driver", is_bot=False, first_name="User"),
                text="Сообщение",
            )

        await asyncio.gather(
            middleware(handler, event(1), {"access_policy": AccessPolicy("test_driver", "test_admin")}),
            middleware(handler, event(2), {"access_policy": AccessPolicy("test_driver", "test_admin")}),
        )
        self.assertEqual(seen, [1, 2])

    async def test_telegram_middleware_blocks_strangers_and_groups(self):
        handler = AsyncMock()
        middleware = AccessMiddleware()
        data = {"access_policy": AccessPolicy("test_driver", "test_admin")}
        for user_id, chat_type in [(999, ChatType.PRIVATE), (101, ChatType.GROUP)]:
            event = Message(
                message_id=1,
                date=datetime.now(UTC),
                chat=Chat(id=101, type=chat_type),
                from_user=User(
                    id=user_id,
                    username="test_driver" if user_id == 101 else "stranger",
                    is_bot=False,
                    first_name="User",
                ),
                text="Привет",
            )
            await middleware(handler, event, data)
        handler.assert_not_awaited()
        event = event.model_copy(update={"chat": Chat(id=101, type=ChatType.PRIVATE)})
        await middleware(handler, event, data)
        handler.assert_awaited_once()

    def test_settings_require_two_distinct_usernames_and_honor_environment(self):
        with patch.dict("os.environ", {}, clear=True):
            values = {
                "telegram_bot_token": "token",
                "gemini_api_key": "key",
                "driver_telegram_username": "@TEST_DRIVER",
                "admin_telegram_username": "test_admin",
                "langfuse_public_key": "pk-lf-test",
                "langfuse_secret_key": "sk-lf-test",
            }
            self.assertEqual(Settings(_env_file=None, **values).session_timeout_seconds, 1800)
            self.assertEqual(Settings(_env_file=None, **values).driver_telegram_username, "test_driver")
            with self.assertRaises(ValidationError):
                Settings(
                    _env_file=None,
                    **{
                        **values,
                        "admin_telegram_username": " @test_driver ",
                    },
                )
            with self.assertRaises(ValidationError):
                Settings(_env_file=None, **{**values, "session_timeout_seconds": 0})
            for username in ("", "@", "https://t.me/test_driver", "two names", "Иван"):
                with self.assertRaises(ValidationError):
                    Settings(_env_file=None, **{**values, "driver_telegram_username": username})
            with patch.dict("os.environ", {"GEMINI_MODEL": "custom-model"}):
                self.assertEqual(Settings(_env_file=None, **values).gemini_model, "custom-model")

    def test_telegram_split_respects_utf16_limit_with_emoji_and_markdown(self):
        reply = LLMReply(
            text="**Рейсы**\n" + "🚚 Казань\n" * 1000,
            processing_time_ms=1500,
            total_tokens=100,
            last_tokens=20,
        )
        chunks = format_llm_reply(reply)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.text.encode("utf-16-le")) // 2 <= 4096 for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
