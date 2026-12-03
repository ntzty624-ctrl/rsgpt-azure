import html
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Any
from ..config import Config
from ..utils.glossary import GlossaryManager
from ..utils.document_linker import DocumentLinker
from ..clients.openai_client import OpenAIClient
from ..clients.chromadb_client import ChromaDBClient
from ..prompts import PROMPT_TEMPLATE
from ..utils.analytics import log_event
from ..utils.doc_numbers import find_document_numbers

logger = logging.getLogger(__name__)


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


class RAGService:
    """Main service for RAG (Retrieval-Augmented Generation) operations."""
    
    def __init__(self, config: Config):
        """
        Args:
            config: Application configuration
        """
        self.config = config
        self.glossary_manager = GlossaryManager(config)
        self.document_linker = DocumentLinker(config)
        self.openai_client = OpenAIClient(config)
        self.chromadb_client = ChromaDBClient(config)
    
    def process_query(self, query_text: str) -> str:
        """
        Process a user query and return formatted response with document links.
        Args:
            query_text: User's query
        Returns:
            str: Formatted response with document suggestions and links
        """
        logger.info(f"Processing query: {query_text[:100]}...")
        # Two analytics events per request, joined by request_id:
        #   rag_query        - short metrics: what happened, how many, how long
        #   rag_query_detail - what was asked, how it was interpreted, what the database returned
        event = {"request_id": uuid.uuid4().hex, "query_chars": len(query_text), "route": "rag"}
        detail = {"request_id": event["request_id"], "query_text": self._loggable_text(query_text)}
        timings: Dict[str, int] = {}
        event["timings_ms"] = timings
        t_total = time.perf_counter()
        stage = "glossary"
        
        try:
            # Abbreviations are hints, not facts: the question is never rewritten
            # (reloads the glossary first if the file changed)
            t = time.perf_counter()
            self.glossary_manager.reload_if_changed()
            glossary_keys = self.glossary_manager.find_acronyms(query_text)
            search_query = self.glossary_manager.search_text(
                query_text, glossary_keys, self.config.glossary_in_search
            )
            timings["glossary"] = _ms(t)
            event["glossary_mode"] = self.config.glossary_in_search
            event["glossary_matched"] = len(glossary_keys)
            event["glossary_meanings"] = sum(
                len(self.glossary_manager.glossary_dict.get(k, [])) for k in glossary_keys
            )
            logger.debug(f"Search query: {search_query}")
            # Interpreted query: the exact text that was embedded and searched
            detail["search_query"] = self._loggable_text(search_query)
            detail["glossary_hints"] = {k: self.glossary_manager.glossary_dict.get(k, []) for k in glossary_keys}
            
            # Generate embedding for query
            stage = "embed"
            t = time.perf_counter()
            query_embedding = self.openai_client.generate_embedding(search_query)
            timings["embed"] = _ms(t)
            
            # Search for relevant documents. If the question names a document
            # (e.g. T-ST-AM-5320, with or without dashes) it is looked up at the same time.
            stage = "search"
            lookup_numbers = find_document_numbers(query_text)
            t = time.perf_counter()
            docs, lookup = self._search_documents(query_embedding, timings, lookup_numbers)
            timings["search_total"] = _ms(t)
            lookup_block = self._lookup_block(lookup)
            event["lookup_requested"] = len(lookup["requested"])
            event["lookup_found"] = len(lookup["found"])
            event["chunks_retrieved"] = len(docs)
            event["docs_in_context"] = len({d["metadata"].get("source") for d in docs})
            detail["doc_numbers_detected"] = lookup["requested"]
            detail["lookup"] = {"found": lookup["found"], "not_found": lookup["not_found"],
                                "failed": lookup["failed"], "chunks": lookup["chunks"]}
            detail["results"] = self._results_summary(docs)
            
            if not docs:
                event["route"] = "no_results"
                return f"{lookup_block}No relevant documents found."
            
            # Generate response
            stage = "llm"
            t = time.perf_counter()
            response_text, tokens = self._generate_response(docs, query_text, glossary_keys)
            timings["llm"] = _ms(t)
            event.update(tokens)
            stage = "links"
            
            # Build metadata lookup for document linker
            doc_metadata = {}
            for doc in docs:
                source = doc["metadata"].get("source", "")
                if source and source not in doc_metadata:
                    doc_metadata[source] = doc["metadata"]
            
            # Add SharePoint links
            final_response = self.document_linker.add_links_to_response(response_text, doc_metadata)
            if lookup_block:
                final_response = f"{lookup_block}**Other results:**\n\n{final_response}"
            
            return final_response
            
        except Exception as e:
            logger.error(f"Error in process_query: {str(e)}", exc_info=True)
            event["route"] = "error"
            log_event("rag_error", request_id=event["request_id"], stage=stage, error=type(e).__name__)
            raise
        finally:
            timings["total"] = _ms(t_total)
            log_event("rag_query", **event)
            detail["route"] = event["route"]
            log_event("rag_query_detail", **detail)
    
    def warm_up(self) -> Dict[str, Any]:
        """Keep-warm: exercise the same path as a real search (glossary check, one embedding,
        one 1-result ChromaDB query) so connections stay open and ChromaDB keeps its index loaded.
        Never raises; returns {"ok", "timings_ms", "error"} for the keep_warm event."""
        timings: Dict[str, int] = {}
        t_total = time.perf_counter()
        stage = "glossary"
        try:
            self.glossary_manager.reload_if_changed()
            stage = "embed"
            t = time.perf_counter()
            embedding = self.openai_client.generate_embedding("keep warm")
            timings["embed"] = _ms(t)
            stage = "search"
            t = time.perf_counter()
            self.chromadb_client.query_collection(embedding, n_results=1)
            timings["search"] = _ms(t)
            return {"ok": True, "timings_ms": timings}
        except Exception as e:
            logger.warning(f"Keep-warm failed at {stage}: {e}", exc_info=True)
            return {"ok": False, "stage": stage, "error": type(e).__name__, "timings_ms": timings}
        finally:
            timings["total"] = _ms(t_total)

    def _loggable_text(self, text: str) -> str:
        """Question text for analytics: full (max 2000 chars) when LOG_QUERY_TEXT=full, else first 100."""
        return text[:2000] if self.config.log_query_text == "full" else text[:100]

    @staticmethod
    def _results_summary(docs: List[Dict[str, Any]], limit: int = 20) -> List[Dict[str, Any]]:
        """What the database search returned, one entry per document in rank order:
        document number, file name, where it came from (lookup / search), pages hit,
        chunk count, best (lowest) distance and every chunk distance (lower = closer)."""
        by_doc: Dict[str, Dict[str, Any]] = {}
        for d in docs:
            meta = d["metadata"]
            key = meta.get("source", "Unknown")
            entry = by_doc.setdefault(key, {
                "doc": meta.get("document_number", ""), "file": key,
                "found_by": "lookup" if d.get("from_lookup") else "search",
                "pages": [], "chunks": 0, "best_distance": None, "distances": [],
            })
            entry["chunks"] += 1
            page = meta.get("page_label", meta.get("page"))
            if page is not None and page not in entry["pages"]:
                entry["pages"].append(page)
            dist = d.get("distance")
            if dist is not None:
                entry["distances"].append(round(dist, 4))
                if entry["best_distance"] is None or dist < entry["best_distance"]:
                    entry["best_distance"] = round(dist, 4)
        return list(by_doc.values())[:limit]

    def _timed_query(self, timings: Dict[str, int], key: str, *args, **kwargs) -> Dict[str, Any]:
        t = time.perf_counter()
        try:
            return self.chromadb_client.query_collection(*args, **kwargs)
        finally:
            timings[key] = _ms(t)

    def _lookup_documents(self, query_embedding: List[float], timings: Dict[str, int],
                          numbers: List[str]) -> Dict[str, Any]:
        """Best-matching chunks inside the named documents. Never fails the request."""
        try:
            return self._timed_query(
                timings, "doc_number_search", query_embedding,
                n_results=self.config.doc_number_n_results,
                where={"$and": [{"document_number": {"$in": numbers}}, {"active": True}]},
            )
        except Exception as e:
            logger.warning(f"Document lookup failed: {e}", exc_info=True)
            return {"failed": True}

    def _lookup_block(self, lookup: Dict[str, Any]) -> str:
        """'Looked for "X": found <link> / not found' lines, built from metadata (not the model)."""
        if not lookup.get("requested"):
            return ""
        lines = ["**Document lookup:**"]
        for number in lookup["requested"]:
            hit = lookup["found"].get(number)
            if lookup.get("failed"):
                status = "lookup unavailable, see results below"
            elif hit:
                name = html.escape(hit["file"] or number)
                status = (f'found <a href="{html.escape(hit["url"], quote=True)}" target="_blank">{name}</a>'
                          if hit["url"] else f"found {name}")
            else:
                status = "not found in the document library"
            lines.append(f'- Looked for "{html.escape(number)}": {status}')
        return "\n".join(lines) + "\n\n"

    def _search_documents(self, query_embedding: List[float], timings: Dict[str, int] = None,
                          lookup_numbers: List[str] = None):
        """
        Args:
            query_embedding: Query embedding vector
            timings: Dict to record search timings into (optional)
            lookup_numbers: Document numbers named in the query, looked up at the same time (optional)
        Returns:
            (docs, lookup): document dictionaries (looked-up documents first, then the
            normal search), and {"requested", "found", "not_found", "chunks"} for the lookup
        """
        timings = timings if timings is not None else {}
        lookup_numbers = lookup_numbers or []

        # Overfetch without a where filter: metadata filtering in ChromaDB
        # scans the whole collection per query (DR-200). Inactive chunks are
        # filtered here instead, then results are trimmed to n_results.
        # The document lookup (filtered) runs in parallel, so it only adds time
        # if it is slower than the normal search.
        with ThreadPoolExecutor(max_workers=2) as pool:
            semantic_future = pool.submit(
                self._timed_query, timings, "semantic_search",
                query_embedding, n_results=self.config.n_results * 2
            )
            lookup_future = (pool.submit(self._lookup_documents, query_embedding, timings, lookup_numbers)
                             if lookup_numbers else None)
            results = semantic_future.result()
            lookup_results = lookup_future.result() if lookup_future else {}

        lookup = {"requested": lookup_numbers, "found": {}, "not_found": [], "chunks": 0,
                  "failed": bool(lookup_results.get("failed"))}
        docs = []
        seen_ids = set()
        for source_results in (lookup_results, results):
            if not source_results.get("documents"):
                continue
            from_lookup = source_results is lookup_results
            docs.extend(self._collect(source_results, seen_ids, len(docs), lookup if from_lookup else None))
        if not lookup["failed"]:
            lookup["not_found"] = [n for n in lookup_numbers if n not in lookup["found"]]
        logger.info(f"Found {len(docs)} relevant documents ({lookup['chunks']} from document lookup)")
        return docs, lookup

    def _collect(self, results: Dict[str, Any], seen_ids: set, already: int, lookup: Dict[str, Any] = None):
        """Turn a Chroma result into document dictionaries (skipping inactive and duplicate chunks)."""
        docs = []
        distances = (results.get("distances") or [[]])[0]
        if results.get("documents"):
            for i, doc_text in enumerate(results["documents"][0]):
                if already + len(docs) >= self.config.n_results:
                    break
                metadata = results["metadatas"][0][i]
                doc_id = results["ids"][0][i]

                if doc_id in seen_ids or not metadata.get("active", True):
                    continue
                seen_ids.add(doc_id)

                if metadata.get("file_name"):
                    metadata["source"] = metadata["file_name"]
                elif doc_id:
                    metadata["source"] = doc_id.split(":")[0]
                
                docs.append({
                    "page_content": doc_text,
                    "metadata": metadata,
                    "distance": distances[i] if i < len(distances) else None,
                    "from_lookup": lookup is not None,
                })
                if lookup is not None:
                    lookup["chunks"] += 1
                    number = metadata.get("document_number", "")
                    lookup["found"].setdefault(number, {
                        "file": metadata.get("file_name", ""),
                        "url": metadata.get("sharepoint_item_url", ""),
                    })

        return docs
    
    def _generate_response(self, docs: List[Dict], query: str, glossary_keys: List[str] = None):
        """
        Generate response using OpenAI based on retrieved documents.
        
        Args:
            docs: List of document dictionaries
            query: User query as typed
            glossary_keys: Glossary entries matched in the query (only these go in the prompt, as possible meanings)
        Returns:
            (response text, token usage)
        """
        # Build context from documents
        context_text = self._build_context(docs)
        
        # Add glossary to context
        glossary_text = self.glossary_manager.get_glossary_text(glossary_keys)
        context_with_glossary = f"{glossary_text}\n\n{context_text}"
        
        # Generate response
        return self.openai_client.generate_chat_response(
            PROMPT_TEMPLATE,
            context=context_with_glossary,
            question=query
        )
    
    def _build_context(self, docs: List[Dict]) -> str:
        """
        Args:
            docs: List of document dictionaries
            
        Returns:
            str: Formatted context text
        """
        context_parts = []
        for doc in docs:
            source = doc["metadata"].get("source", "Unknown")
            page = doc["metadata"].get("page_label", 
                                      doc["metadata"].get("page", "N/A"))
            content = doc["page_content"]
            
            context_parts.append(
                f'Document: "{source}"\n'
                f'Page: {page}\n\n'
                f'{content}'
            )
        
        return "\n\n---\n\n".join(context_parts)