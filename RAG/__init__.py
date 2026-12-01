import logging
import os
import azure.functions as func
from dotenv import load_dotenv
from .services.rag_service import RAGService
from .config import Config

# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _setup_telemetry():
    """Send analytics events (logger "rag.analytics") to Application Insights customEvents
    via Azure Monitor OpenTelemetry. Only our events: no tracing, metrics or auto-instrumentation,
    so the host's existing Application Insights logging is unchanged. Never breaks requests."""
    if not os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING"):
        logger.info("APPLICATIONINSIGHTS_CONNECTION_STRING not set - analytics events go to logs only")
        return
    try:
        from azure.monitor.opentelemetry import configure_azure_monitor
        # Events (logs) only. The distro reads these standard settings; its
        # disable_tracing / disable_metrics arguments are overridden by them.
        os.environ.setdefault("OTEL_TRACES_EXPORTER", "none")
        os.environ.setdefault("OTEL_METRICS_EXPORTER", "none")
        configure_azure_monitor(
            logger_name="rag.analytics",
            enable_performance_counters=False,
            instrumentation_options={name: {"enabled": False} for name in (
                "azure_sdk", "django", "fastapi", "flask", "psycopg2", "requests", "urllib", "urllib3")},
        )
        logger.info("Azure Monitor OpenTelemetry enabled for analytics events (customEvents)")
    except Exception as e:
        logger.warning(f"Azure Monitor OpenTelemetry not enabled: {e}")


_setup_telemetry()

#Singleton 
_rag_service = None
_config = None

def main(req: func.HttpRequest, context: func.Context) -> func.HttpResponse:
    """
    Azure Function HTTP trigger endpoint for document query processing.
    Requires function key authentication.
    Args:
        req: HTTP request with query_text parameter
        context: Function invocation context (invocation_id is added to analytics events)
        
    Returns:
        func.HttpResponse: Formatted response with document suggestions and feedback link
    """
    logger.info('Azure Function triggered.')
    
    try:
        # Extract query text from request
        query_text = _extract_query_text(req)
        
        if not query_text:
            return func.HttpResponse(
                "Please pass a query_text on the query string or in the request body",
                status_code=400
            )
        
        # Initialize service and process query
        global _rag_service, _config
        
        if _config is None:
            logger.info("Initializing Config singleton")
            _config = Config()
            logger.info("Config singleton initialized successfully")
        
        if _rag_service is None:
            logger.info("Initializing RAG service singleton")
            _rag_service = RAGService(_config)
            logger.info("RAG service singleton initialized successfully")
        
        # Process the query
        result = _rag_service.process_query(query_text, invocation_id=getattr(context, "invocation_id", None))
        
        return func.HttpResponse(f"\n{result}")
        
    except Exception as e:
        logger.error(f"Error processing request: {str(e)}", exc_info=True)
        logger.warning("Error detected - resetting singletons for next request")
        
        # Reset singletons on error to allow recovery
        _rag_service = None
        _config = None
        
        return func.HttpResponse(
            f"An error occurred while processing your request: {str(e)}",
            status_code=500
        )


def _extract_query_text(req: func.HttpRequest) -> str:
    """
    Extract query_text from request parameters or body.
    
    Args:
        req: HTTP request object
        
    Returns:
        str: Extracted query text or None
    """
    query_text = req.params.get('query_text')
    
    if not query_text:
        try:
            req_body = req.get_json()
            query_text = req_body.get('query_text') if req_body else None
        except (ValueError, AttributeError):
            pass
    
    return query_text