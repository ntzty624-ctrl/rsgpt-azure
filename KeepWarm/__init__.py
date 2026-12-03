"""Keep-warm timer: every 5 minutes, run a tiny search so the Function instance, its
connections to Azure OpenAI and ChromaDB, and ChromaDB's loaded index stay warm.

Disable without a redeploy with the app setting AzureWebJobs.KeepWarm.Disabled = true.
"""
import logging
import time

import azure.functions as func

from ..RAG import get_service, reset_service
from ..RAG.utils.analytics import log_event

logger = logging.getLogger(__name__)


def main(timer: func.TimerRequest) -> None:
    t = time.perf_counter()
    cold = False
    try:
        from .. import RAG
        cold = RAG._rag_service is None  # service not built yet = this instance was cold
        result = get_service().warm_up()
    except Exception as e:  # service could not be created (config / connection)
        logger.warning(f"Keep-warm could not create the service: {e}", exc_info=True)
        reset_service()
        result = {"ok": False, "stage": "init", "error": type(e).__name__, "timings_ms": {}}
    result["timings_ms"]["with_init"] = round((time.perf_counter() - t) * 1000)
    log_event("keep_warm", cold_instance=cold, past_due=bool(getattr(timer, "past_due", False)), **result)
