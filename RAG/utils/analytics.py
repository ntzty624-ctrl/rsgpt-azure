import json
import logging

logger = logging.getLogger("rag.analytics")

EVENT_PREFIX = "rag_event "
# Azure Monitor OpenTelemetry sends a log record carrying this attribute to the
# customEvents table (name = its value, other attributes = customDimensions).
CUSTOM_EVENT_KEY = "microsoft.custom_event.name"

# LogRecord attribute names that `extra` must not overwrite
_RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


def _flatten(fields: dict, prefix: str = "") -> dict:
    """OpenTelemetry attributes must be flat primitives: {"timings_ms": {"embed": 5}} -> {"timings_ms_embed": 5}."""
    out = {}
    for key, value in fields.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}_"))
        elif value is None:
            continue
        elif isinstance(value, (bool, int, float, str)):
            out[name] = value
        else:
            out[name] = json.dumps(value, default=str)
    return {(f"rag_{k}" if k in _RESERVED else k): v for k, v in out.items()}


def log_event(event: str, **fields) -> dict:
    """Emit one structured analytics event.

    - Always a log line: rag_event {"event": "rag_query", ...} (console, App Insights traces).
    - With Azure Monitor OpenTelemetry configured (see RAG/__init__.py), also a customEvents
      row named after the event, with the fields (flattened) as customDimensions.
    """
    payload = {"event": event, **fields}
    extra = {CUSTOM_EVENT_KEY: event, **_flatten(fields)}
    logger.info(EVENT_PREFIX + json.dumps(payload, default=str), extra=extra)
    return payload
