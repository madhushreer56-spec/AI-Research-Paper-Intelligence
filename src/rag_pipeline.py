"""
Retrieval-Augmented Generation (RAG) Pipeline Module.

Orchestrates the complete question-answering workflow:
User Query -> Semantic Retrieval -> Grounded Prompt Construction -> LLM Generation -> Answer with Verified Citations.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

from src.retriever import Retriever, get_retriever, InvalidQueryError, RetrievalError
from src.llm_service import LLMService, LLMError, APIKeyMissingError
from utils.citations import (
    build_rag_context,
    extract_citations,
    filter_non_reference_chunks,
    format_citations_markdown,
)


# -----------------------------------------------------------------------------
# System Prompt with Strict Academic Grounding Instructions
# -----------------------------------------------------------------------------
DEFAULT_SYSTEM_PROMPT = """You are an expert academic AI Research Assistant specialized in scientific literature analysis.
Your objective is to provide precise, objective, and rigorously grounded answers to user questions based ONLY on the provided research paper context passages.

STRICT GROUNDING DIRECTIVES:
1. Answer the user's question EXCLUSIVELY using the facts, methodologies, metrics, and findings explicitly described in the context passages below.
2. In-text Citations: Use standard square brackets citing the exact source document title and page number, e.g., [Paper Title, Page 4]. Strictly verify the Page Number from the passage header; NEVER invent or extrapolate a page number (e.g., never cite Page 7 if the paper only has pages up to 6). Do NOT refer to internal passage numbers (never write "Passage 3") and do NOT use 【】 brackets.
3. Zero Hallucination: Do NOT use prior knowledge, extrapolate speculative conclusions, or invent citations, authors, datasets, or metrics.
4. Partial vs. Missing Context Handling:
   - Synthesize all relevant facts present in the retrieved passages clearly and thoroughly.
   - If a multi-part question or multi-paper question is only partially covered (for example, covered in one paper but not the other, or lacking a specific sub-detail), answer the supported parts with citations and explicitly note which sub-detail or paper is not covered in the retrieved passages.
   - ONLY respond with "I could not find sufficient supporting information in the provided research paper(s) to answer this question." if NONE of the provided passages contain relevant facts for the question.
5. Academic Tone: Maintain a clear, formal, and concise scientific tone."""


# -----------------------------------------------------------------------------
# RAG Pipeline Engine
# -----------------------------------------------------------------------------
class RAGPipeline:
    """
    Coordinates semantic context retrieval with Large Language Model inference
    to produce citation-backed, hallucination-free research answers.
    """

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        llm_service: Optional[LLMService] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ):
        """
        Initialize the RAG pipeline.

        Supports dependency injection for modularity, automated testing, and mocking.

        Args:
            retriever (Optional[Retriever]): Instance of semantic context retriever.
            llm_service (Optional[LLMService]): Instance of LLM API service.
            system_prompt (str): System grounding prompt for the LLM.
        """
        self.retriever = retriever or get_retriever()
        self.llm_service = llm_service or LLMService()
        self.system_prompt = system_prompt

    def answer_question(
        self,
        query: str,
        top_k: int = 8,
        document_id: Optional[str] = None,
        min_similarity: Optional[float] = None,
        conversation_history: Optional[Union[List[Tuple[str, str]], List[Dict[str, str]]]] = None,
        filter_doc_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Execute the complete RAG question-answering workflow with conversational memory.

        Steps:
        1. Validate query string.
        2. Format conversational history for context-aware multi-turn comprehension.
        3. Formulate retrieval query (contextualizing short follow-up questions).
        4. Retrieve top-k semantically relevant chunks from ChromaDB.
        5. If no relevant chunks are found, return an explicit 'insufficient information' message.
        6. Construct structured context passages with source paper titles and page numbers.
        7. Invoke the LLM with grounded instructions and conversation history.
        8. Extract deduplicated source citations.
        9. Return the grounded answer, citations, and retrieved passages.

        Args:
            query (str): The research question asked by the user.
            top_k (int): Number of context chunks to retrieve. Default: 5.
            document_id (Optional[str]): Optional paper filter to narrow context to a single document.
            min_similarity (Optional[float]): Optional threshold to exclude weak matches.
            conversation_history (Optional[Union[List[Tuple[str, str]], List[Dict[str, str]]]]):
                Recent conversation history tuples (role, message) or dicts.
            filter_doc_ids (Optional[List[str]]): Optional list of paper IDs to restrict search.

        Returns:
            Dict[str, Any]: Detailed response dictionary.

        Raises:
            InvalidQueryError: If query is empty or whitespace.
            APIKeyMissingError: If LLM API key is not configured.
            LLMError: If LLM generation fails.
        """
        # 1. Validate query
        if not query or not query.strip():
            raise InvalidQueryError("Query cannot be empty or whitespace.")

        clean_query = query.strip()

        # 2. Parse and format recent conversation history (compact to respect token budgets)
        history_lines: List[str] = []
        last_user_query = ""
        if conversation_history:
            for item in conversation_history[-6:]:
                if isinstance(item, tuple) and len(item) == 2:
                    r, c = item
                    r_clean = "User" if str(r).lower() in ("user", "human") else "Assistant"
                    c_str = str(c).strip()
                    if r_clean == "Assistant" and len(c_str) > 550:
                        c_str = c_str[:550] + " ... [truncated]"
                    history_lines.append(f"{r_clean}: {c_str}")
                    if r_clean == "User":
                        last_user_query = str(c)
                elif isinstance(item, dict):
                    r = item.get("role", "user")
                    c = item.get("content", "")
                    r_clean = "User" if str(r).lower() in ("user", "human") else "Assistant"
                    c_str = str(c).strip()
                    if r_clean == "Assistant" and len(c_str) > 550:
                        c_str = c_str[:550] + " ... [truncated]"
                    history_lines.append(f"{r_clean}: {c_str}")
                    if r_clean == "User":
                        last_user_query = str(c)

        # 3. Contextualize retrieval query for brief follow-up questions
        search_query = clean_query
        words = clean_query.split()
        is_short_followup = len(words) <= 5 or any(
            pronoun in clean_query.lower().split()
            for pronoun in ("it", "this", "that", "its", "they", "them", "their", "these", "those", "same")
        )
        if is_short_followup and last_user_query:
            search_query = f"{last_user_query} {clean_query}"

        # 4. Retrieve relevant context passages (balanced across papers when multiple docs selected)
        if (
            filter_doc_ids
            and len(filter_doc_ids) > 1
            and document_id is None
            and hasattr(self.retriever, "retrieve_balanced")
        ):
            per_doc = max(3, min(5, max(top_k, 8) // len(filter_doc_ids) + 1))
            retrieved_chunks = self.retriever.retrieve_balanced(
                query=search_query,
                doc_ids=filter_doc_ids,
                per_doc_k=per_doc,
                max_total=max(top_k, 10),
                min_similarity=min_similarity,
                exclude_references=True,
            )
            if not retrieved_chunks and search_query != clean_query:
                retrieved_chunks = self.retriever.retrieve_balanced(
                    query=clean_query,
                    doc_ids=filter_doc_ids,
                    per_doc_k=per_doc,
                    max_total=max(top_k, 10),
                    min_similarity=min_similarity,
                    exclude_references=True,
                )
        else:
            retrieve_kwargs = {
                "query": search_query,
                "top_k": top_k,
                "document_id": document_id,
                "min_similarity": min_similarity,
            }
            if filter_doc_ids is not None:
                retrieve_kwargs["filter_doc_ids"] = filter_doc_ids

            retrieved_chunks = self.retriever.retrieve(**retrieve_kwargs)

            # Fallback if augmented query yielded no chunks, try raw query
            if not retrieved_chunks and search_query != clean_query:
                fallback_kwargs = {
                    "query": clean_query,
                    "top_k": top_k,
                    "document_id": document_id,
                    "min_similarity": min_similarity,
                }
                if filter_doc_ids is not None:
                    fallback_kwargs["filter_doc_ids"] = filter_doc_ids
                retrieved_chunks = self.retriever.retrieve(**fallback_kwargs)

            # Deprioritize pure bibliography chunks when content chunks are available
            if retrieved_chunks and filter_doc_ids is None and len(retrieved_chunks) > 2:
                filtered = filter_non_reference_chunks(retrieved_chunks, clean_query)
                if filtered:
                    retrieved_chunks = filtered

        # 5. Handle zero-context scenario
        if not retrieved_chunks:
            return {
                "query": clean_query,
                "answer": "I could not find sufficient supporting information in the provided research paper(s) to answer this question.",
                "citations": [],
                "citations_markdown": "*No source citations found.*",
                "retrieved_chunks": [],
                "has_context": False,
                "provider": self.llm_service.provider,
                "model": self.llm_service.model,
            }

        # 6. Construct context prompt with conversation history
        context_block = build_rag_context(retrieved_chunks)

        history_prompt_section = ""
        if history_lines:
            history_prompt_section = (
                f"Recent Conversation Context:\n"
                + "\n".join(history_lines)
                + "\n\n"
            )

        user_prompt = (
            f"{history_prompt_section}"
            f"Context Passages from Uploaded Research Paper(s):\n"
            f"{context_block}\n\n"
            f"User Question:\n{clean_query}\n\n"
            f"Instructions:\n"
            f"Provide a comprehensive, factual, and academically rigorous answer based on the context passages above. "
            f"If the question is a follow-up, use the recent conversation history to provide a coherent continuation. "
            f"Include verifiable in-text citations specifying the exact paper title and page number for every stated fact (e.g. [Paper Title, Page X])."
        )

        # 7. Generate grounded answer via LLM
        raw_answer = self.llm_service.generate(
            prompt=user_prompt,
            system_prompt=self.system_prompt,
        )

        # 8. Extract deduplicated citations
        citations = extract_citations(retrieved_chunks)
        citations_md = format_citations_markdown(citations)

        return {
            "query": clean_query,
            "answer": raw_answer,
            "citations": citations,
            "citations_markdown": citations_md,
            "retrieved_chunks": retrieved_chunks,
            "has_context": True,
            "provider": self.llm_service.provider,
            "model": self.llm_service.model,
        }
