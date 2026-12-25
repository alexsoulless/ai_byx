import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import uuid4
from zoneinfo import ZoneInfo

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_litellm import ChatLiteLLM, ChatLiteLLMRouter
from langfuse import Langfuse, propagate_attributes
from langgraph.graph.state import CompiledStateGraph
from litellm import get_supported_openai_params, logging_callback_manager
from litellm.router import Router
from yaml import safe_load

from app.access import AccessPolicy
from app.config import Settings
from app.llm.fallback_logging import fallback_logger
from app.llm.prompts import PROMPT_VERSION
from app.models import LLMReply
from app.repositories import ConversationRepository
from app.repositories.conversations import Conversation, PendingReply
from app.tracing import telegram_message_key

_FAILURE_DESCRIPTIONS = {
    "LLM_ERROR": "Обработка завершилась ошибкой до отправки ответа.",
    "TIMEOUT": "Истекло время ожидания ответа модели.",
    "INTERRUPTED": "Обработка запроса прервалась до отправки ответа.",
}


class LLMService(Protocol):
    async def answer(
        self,
        *,
        telegram_chat_id: int,
        telegram_user_id: int,
        telegram_username: str | None,
        telegram_message_id: int,
        text: str,
        message_time: datetime,
        received_at: datetime | None = None,
        message_thread_id: int | None = None,
    ) -> LLMReply | None: ...


class _ChatLiteLLMWithResponseModel(ChatLiteLLM):
    def _create_chat_result(self, response: Mapping[str, Any], **params: Any) -> ChatResult:
        result = super()._create_chat_result(response, **params)
        model_name = response.get("model")
        # A routed response may echo the request alias. Use the selected deployment if known.
        if isinstance(self, ChatLiteLLMRouter) and result.generations:
            model_id = result.generations[0].message.response_metadata.get("model_id")
            deployment = self.router.registry().deployment(model_id) if model_id else None
            if deployment and (not model_name or model_name in (params.get("model"), deployment.model_name)):
                deployment_model = deployment.litellm_params.model
                if "*" not in deployment_model:
                    model_name = deployment_model

        # Langfuse reads this field at on_llm_end to update the generation's model.
        if isinstance(model_name, str) and model_name:
            result.llm_output = {**(result.llm_output or {}), "model_name": model_name}
        return result


class _ChatLiteLLMRouterWithResponseModel(_ChatLiteLLMWithResponseModel, ChatLiteLLMRouter):
    pass


def create_chat_model(settings: Settings) -> BaseChatModel:
    if settings.litellm_config is not None:
        return _create_chat_model_from_config(settings)

    model = settings.litellm_model or f"gemini/{settings.gemini_model.removeprefix('models/')}"
    api_key = settings.litellm_api_key
    if model.startswith("gemini/") and not api_key:
        api_key = settings.gemini_api_key
    model_kwargs = {"reasoning_effort": "low"} if model == "gemini/gemini-3.6-flash" else {}
    supported_params = get_supported_openai_params(model=model) or ()
    return _ChatLiteLLMWithResponseModel(
        model=model,
        api_key=api_key.get_secret_value() if api_key else None,
        api_base=settings.litellm_api_base or None,
        temperature=settings.temperature if "temperature" in supported_params else None,
        request_timeout=settings.request_timeout_seconds,
        max_retries=3,
        model_kwargs=model_kwargs,
    )


def _create_chat_model_from_config(settings: Settings) -> BaseChatModel:
    path = settings.litellm_config
    assert path is not None
    config = safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("model_list"), list) or not config["model_list"]:
        raise ValueError(f"В {path} нужен непустой список model_list")
    router_settings = config.get("router_settings")
    if not isinstance(router_settings, dict):
        raise TypeError(f"В {path} router_settings должен быть YAML-словарём")
    primary_model = settings.litellm_model
    fallbacks = router_settings.get("fallbacks") or []
    if not primary_model:
        primary_model = next((name for rule in fallbacks for name in rule if name != "*"), None)

    if settings.litellm_api_base:
        if not settings.litellm_api_key:
            raise ValueError("Укажите LITELLM_API_KEY для LiteLLM Proxy")
        return _ChatLiteLLMWithResponseModel(
            model=f"litellm_proxy/{primary_model or config['model_list'][0]['model_name']}",
            api_base=settings.litellm_api_base,
            api_key=settings.litellm_api_key.get_secret_value(),
            temperature=None,
            request_timeout=settings.request_timeout_seconds,
            max_retries=0,
        )

    for deployment in config["model_list"]:
        params = deployment["litellm_params"]
        if params["model"].startswith("gemini/") and params.get("api_key") in (
            None, "os.environ/GEMINI_API_KEY", "os.environ/GOOGLE_API_KEY",
        ):
            if not settings.gemini_api_key:
                raise ValueError("Укажите GEMINI_API_KEY или GOOGLE_API_KEY")
            params["api_key"] = settings.gemini_api_key.get_secret_value()
    router_settings.setdefault("timeout", settings.request_timeout_seconds)
    router = Router(model_list=config["model_list"], **router_settings)
    logging_callback_manager.add_litellm_callback(fallback_logger)
    default_model = router.registry().all()[0]["model_name"]
    model = _ChatLiteLLMRouterWithResponseModel(router=router, model=default_model)
    if primary_model:
        model.set_default_model(primary_model)
    return model


def _used_tokens(messages: Sequence[AnyMessage]) -> int:
    return sum(
        int((message.usage_metadata or {}).get("total_tokens", 0))
        for message in messages
        if isinstance(message, AIMessage)
    )


class AgentService:
    def __init__(
        self,
        *,
        agent: CompiledStateGraph,
        conversations: ConversationRepository,
        access: AccessPolicy,
        timezone_name: str = "Europe/Moscow",
        timeout: float = 120,
        max_model_calls: int = 6,
        callbacks: Sequence[BaseCallbackHandler] = (),
        langfuse: Langfuse | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._agent = agent
        self._conversations = conversations
        self._access = access
        self._timezone = ZoneInfo(timezone_name)
        self._timeout = timeout
        self._recursion_limit = 2 * max_model_calls + 3
        self._callbacks = list(callbacks)
        self._langfuse = langfuse
        self._now = now
        self._user_locks: dict[int, asyncio.Lock] = {}

    async def answer(
        self,
        *,
        telegram_chat_id: int,
        telegram_user_id: int,
        telegram_username: str | None,
        telegram_message_id: int,
        text: str,
        message_time: datetime,
        received_at: datetime | None = None,
        message_thread_id: int | None = None,
    ) -> LLMReply | None:
        actor = self._access.require(telegram_user_id, telegram_username)
        if not text.strip():
            raise ValueError("Сообщение не должно быть пустым.")
        received_at = received_at or self._now()
        local_message_time = message_time.astimezone(self._timezone).isoformat()
        async with self._lock_for(telegram_user_id):
            conversation = await self._conversations.begin_message(
                telegram_chat_id,
                actor.user_id,
                telegram_message_id,
                received_at,
                text=text,
                message_time=local_message_time,
            )
            if conversation is None:
                return None
            started = time.perf_counter()
            session_id = conversation.session_id
            trace_metadata = {
                # Export the logical thread; legacy checkpoint keys keep their stored format.
                "thread_id": f"telegram:{telegram_chat_id}:{session_id}",
                "message_id": telegram_message_key(telegram_chat_id, telegram_message_id),
                "telegram_chat_id": telegram_chat_id,
                "telegram_message_id": telegram_message_id,
                "telegram_username": actor.username,
                "prompt_version": PROMPT_VERSION,
            }
            config = RunnableConfig(
                callbacks=self._callbacks,
                recursion_limit=self._recursion_limit,
                configurable={
                    "thread_id": conversation.conversation_id,
                    "telegram_user_id": actor.user_id,
                    "telegram_username": actor.username,
                    "telegram_chat_id": telegram_chat_id,
                    "telegram_message_id": telegram_message_id,
                    "role": actor.role.value,
                    "message_time": local_message_time,
                    "timezone": str(self._timezone),
                },
                metadata={
                    **trace_metadata,
                    "langfuse_session_id": session_id,
                    "langfuse_user_id": str(actor.user_id),
                },
                run_name="ai_byx",
            )
            trace = (
                self._langfuse.start_as_current_observation(name="telegram-turn", input=text)
                if self._langfuse is not None else nullcontext()
            )
            attributes = (
                propagate_attributes(
                    trace_name="ai_byx", session_id=session_id, user_id=str(actor.user_id), metadata=trace_metadata,
                )
                if self._langfuse is not None else nullcontext()
            )
            # Stamp the active Telegram request as well as the agent observations.
            with attributes, trace as observation:
                if observation is not None:
                    config["metadata"]["langfuse_trace_id"] = observation.trace_id
                try:
                    load_history = (
                        observation.start_as_current_observation(name="load-conversation-history")
                        if observation is not None else nullcontext()
                    )
                    with load_history:
                        history, previous_tokens = await self._prepare_history(
                            conversation, config, telegram_chat_id, telegram_message_id,
                        )
                    async with asyncio.timeout(self._timeout):
                        result = await self._agent.ainvoke(
                            {
                                "messages": [*history, HumanMessage(content=text)],
                                "model_calls": 0,
                                "tool_calls": 0,
                            },
                            config=config,
                        )
                    messages = result["messages"]
                    last = messages[-1]
                    if not isinstance(last, AIMessage) or not last.text:
                        raise RuntimeError("Модель не вернула текстовый ответ.")
                    total_tokens = _used_tokens(messages)
                    reply = LLMReply(
                        text=last.text,
                        processing_time_ms=round((time.perf_counter() - started) * 1000),
                        total_tokens=total_tokens,
                        last_tokens=max(0, total_tokens - previous_tokens),
                    )
                    save_reply = (
                        observation.start_as_current_observation(name="save-reply")
                        if observation is not None else nullcontext()
                    )
                    with save_reply:
                        committed = await self._conversations.finish_message(
                            telegram_chat_id,
                            telegram_message_id,
                            pending_reply=PendingReply(actor, reply, message_thread_id),
                            conversation_id=conversation.conversation_id,
                            checkpoint_thread_id=config.get("configurable", {})["thread_id"],
                        )
                    if observation is not None and committed:
                        observation.update(output=reply.text)
                    return reply if committed else None
                except asyncio.CancelledError:
                    if observation is not None:
                        observation.update(level="ERROR", status_message="INTERRUPTED")
                    await self._conversations.fail_message(telegram_chat_id, telegram_message_id, "INTERRUPTED")
                    raise
                except Exception as error:
                    code = "TIMEOUT" if isinstance(error, TimeoutError) else "LLM_ERROR"
                    if observation is not None:
                        observation.update(level="ERROR", status_message=code)
                    await self._conversations.fail_message(telegram_chat_id, telegram_message_id, code)
                    raise

    async def _prepare_history(
        self, conversation: Conversation, config: RunnableConfig, chat_id: int, message_id: int,
    ) -> tuple[list[AnyMessage], int]:
        unanswered = conversation.unanswered
        checkpoint_id = unanswered[0].checkpoint_id if unanswered else None
        configurable = config.get("configurable", {})
        messages: list[AnyMessage] = []
        # An empty ID records a previously verified empty history. NULL means no run started yet.
        if checkpoint_id != "":
            read_configurable = {"thread_id": conversation.conversation_id}
            if checkpoint_id is not None:
                read_configurable["checkpoint_id"] = checkpoint_id
            previous = await self._agent.aget_state(RunnableConfig(configurable=read_configurable))
            messages = list(previous.values.get("messages", []))
            if checkpoint_id is None:
                await self._conversations.remember_checkpoint(
                    chat_id,
                    unanswered[0].message_id if unanswered else message_id,
                    previous.config.get("configurable", {}).get("checkpoint_id") or "",
                )
        previous_tokens = _used_tokens(messages)
        if not unanswered:
            return [], previous_tokens

        # A fresh execution thread receives the last safe transcript, never pending graph tasks.
        session_thread = conversation.conversation_id.split("/", 1)[0]
        configurable["thread_id"] = f"{session_thread}/{uuid4().hex}"
        for turn in unanswered:
            description = _FAILURE_DESCRIPTIONS[turn.failure_code]
            messages.extend((
                HumanMessage(content=turn.text),
                AIMessage(content=(
                    f"[Служебная отметка: LLM не ответила на сообщение от {turn.message_time}. "
                    f"{turn.failure_code}. {description}]"
                )),
            ))
        return messages, previous_tokens

    def _lock_for(self, user_id: int) -> asyncio.Lock:
        return self._user_locks.setdefault(user_id, asyncio.Lock())
