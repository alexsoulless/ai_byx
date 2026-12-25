import json
import logging

from litellm.integrations.custom_logger import CustomLogger

logger = logging.getLogger("LiteLLM Router")


class FallbackLogger(CustomLogger):
    """Records routing decisions in the process running the LiteLLM router."""

    async def log_success_fallback_event(
        self, original_model_group: str, kwargs: dict, original_exception: Exception,
    ) -> None:
        self._log_fallback("success", original_model_group, kwargs, original_exception)

    async def log_failure_fallback_event(
        self, original_model_group: str, kwargs: dict, original_exception: Exception,
    ) -> None:
        self._log_fallback("failure", original_model_group, kwargs, original_exception)

    @staticmethod
    def _log_fallback(outcome: str, original_model_group: str, kwargs: dict, error: Exception) -> None:
        correlation = kwargs.get("litellm_metadata")
        if not isinstance(correlation, dict):
            return
        session_id = correlation.get("session_id")
        if not isinstance(session_id, str):
            return
        logger.info("litellm_fallback %s", json.dumps({
            "session_id": session_id,
            "message_id": correlation.get("message_id"),
            "langfuse_trace_id": correlation.get("langfuse_trace_id"),
            "model_call": correlation.get("model_call"),
            "litellm_call_id": kwargs.get("litellm_call_id"),
            "from_model": original_model_group,
            "to_model": kwargs.get("model"),
            "fallback_depth": kwargs.get("fallback_depth"),
            "outcome": outcome,
            "trigger_error": type(error).__name__,
            "trigger_status_code": getattr(error, "status_code", None),
        }))


fallback_logger = FallbackLogger()
