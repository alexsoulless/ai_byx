import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_litellm import ChatLiteLLM, ChatLiteLLMRouter
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.llm.prompts import AGENT_PROMPT


class AgentState(MessagesState):
    model_calls: int
    tool_calls: int


def create_ai_byx_agent(
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver,
    tools: list[BaseTool],
    *,
    max_model_calls: int = 6,
    max_tool_calls: int = 12,
) -> CompiledStateGraph:
    bound_model = model.bind_tools(tools)
    by_name = {tool.name: tool for tool in tools}
    uses_litellm_proxy = (
        isinstance(model, ChatLiteLLM)
        and not isinstance(model, ChatLiteLLMRouter)
        and (model.model_name or model.model).startswith("litellm_proxy/")
    )

    async def call_model(state: AgentState, config: RunnableConfig) -> dict:
        if state["model_calls"] >= max_model_calls:
            raise RuntimeError("Превышен лимит обращений к модели.")
        context = config.get("configurable", {})
        prompt = AGENT_PROMPT + (
            f"\n\nСерверный контекст текущей реплики: роль={context['role']}; "
            f"время сообщения={context['message_time']}; часовой пояс={context['timezone']}. "
            f"После текущего вызова останется вызовов модели: {max_model_calls - state['model_calls'] - 1}. "
            f"Доступно вызовов инструментов: {max_tool_calls - state['tool_calls']}. "
            "Для ответа после инструмента нужен ещё один вызов модели."
        )
        model_options = {}
        trace_metadata = config.get("metadata", {})
        session_id = trace_metadata.get("langfuse_session_id")
        user_id = trace_metadata.get("langfuse_user_id")
        username = trace_metadata.get("telegram_username")
        model_call = state["model_calls"] + 1
        correlation: dict[str, int | str] = {"model_call": model_call}
        for key in ("message_id", "langfuse_trace_id"):
            if isinstance(value := trace_metadata.get(key), str):
                correlation[key] = value
        if (
            uses_litellm_proxy
            and isinstance(session_id, str)
            and isinstance(user_id, str)
        ):
            model_options["extra_body"] = {"litellm_session_id": session_id}
            headers = {
                "x-litellm-customer-id": user_id,
                "x-litellm-spend-logs-metadata": json.dumps(
                    {
                        **correlation,
                        "telegram_username": username,
                        "prompt_version": trace_metadata.get("prompt_version"),
                    }
                ),
            }
            if isinstance(username, str) and username:
                headers["x-litellm-tags"] = f"telegram_username:{username}"
            model_options["extra_headers"] = headers
        elif isinstance(model, ChatLiteLLMRouter) and isinstance(session_id, str):
            model_options["litellm_metadata"] = {"session_id": session_id, **correlation}
        reply = await bound_model.ainvoke(
            [SystemMessage(content=prompt), *state["messages"]],
            config={**config, "metadata": {**trace_metadata, "model_call": model_call}},
            **model_options,
        )
        if not isinstance(reply, AIMessage) or (
            not reply.text and not reply.tool_calls
        ):
            raise RuntimeError("Модель не вернула текстовый ответ или действие.")
        return {"messages": [reply], "model_calls": model_call}

    async def execute_tools(state: AgentState, config: RunnableConfig) -> dict:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            raise TypeError("Ожидалось сообщение модели с действиями.")
        calls = last_message.tool_calls
        if state["tool_calls"] + len(calls) > max_tool_calls:
            raise RuntimeError("Превышен лимит действий на сообщение.")
        messages = []
        # Sequential tools preserve the order of changes within one user message.
        for call in calls:
            try:
                if call["name"] not in by_name:
                    result = {"success": False, "message": "Неизвестный инструмент."}
                else:
                    result = await by_name[call["name"]].ainvoke(
                        call["args"], config=config
                    )
            except (ValueError, PermissionError) as error:
                result = {"success": False, "message": str(error)}
            messages.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=False),
                    tool_call_id=call["id"],
                    name=call["name"],
                )
            )
        return {"messages": messages, "tool_calls": state["tool_calls"] + len(calls)}

    def after_model(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("tools", execute_tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", after_model)
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer, name="ai_byx")
