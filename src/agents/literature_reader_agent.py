import time
from typing import Any, Dict, List, Optional, Type, Union

from ..models import SemanticModel, VectorStore
from ..processors import LiteratureProcessor, LiteratureStore
from ..tools import Config, Logger, Utils
from .agent_base import AgentBase, AgentMessage, AgentResponse, AgentStatus


class LiteratureReaderAgent(AgentBase):
    def __init__(
        self,
        agent_id: str = "lit_reader_001",
        agent_name: str = "Literature Reader Agent",
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
        literature_processor: Optional[LiteratureProcessor] = None,
        literature_store: Optional[LiteratureStore] = None,
        vector_store: Optional[VectorStore] = None,
        semantic_model: Optional[SemanticModel] = None,
    ):
        super().__init__(
            agent_id=agent_id,
            agent_name=agent_name,
            agent_type="literature_reader",
            config=config,
            logger=logger,
        )

        self._literature_processor = literature_processor or LiteratureProcessor(
            config=self.config, logger=self.logger
        )
        self._literature_store = literature_store
        self._vector_store = vector_store
        self._semantic_model = semantic_model

    def get_capabilities(self) -> List[str]:
        return [
            "parse_pdf_documents",
            "extract_text_content",
            "extract_metadata",
            "extract_references",
            "extract_figures_tables",
            "chunk_text_for_analysis",
            "index_document_vectors",
            "semantic_search_in_literature",
        ]

    def execute(self, task: Optional[Dict[str, Any]] = None) -> AgentResponse:
        if task is None:
            return AgentResponse(
                success=False,
                errors=["No task provided to LiteratureReaderAgent"],
            )

        start_time = time.time()
        self._current_task = task

        try:
            task_type = task.get("task_type", "")

            if task_type == "process_pdf":
                response = self._process_pdf(task)
            elif task_type == "process_directory":
                response = self._process_directory(task)
            elif task_type == "search_literature":
                response = self._search_literature(task)
            elif task_type == "get_literature_info":
                response = self._get_literature_info(task)
            elif task_type == "extract_summaries":
                response = self._extract_summaries(task)
            else:
                response = AgentResponse(
                    success=False,
                    errors=[f"Unknown task type: {task_type}"],
                )

            execution_time = time.time() - start_time
            self.record_execution(task, response, execution_time)

            return response

        except Exception as e:
            self._status = AgentStatus.ERROR
            error_msg = f"LiteratureReaderAgent execution failed: {e}"
            self.logger.error(error_msg)

            return AgentResponse(
                success=False,
                errors=[error_msg],
            )

    def _process_pdf(self, task: Dict[str, Any]) -> AgentResponse:
        pdf_path = task.get("pdf_path")
        if not pdf_path:
            return AgentResponse(
                success=False,
                errors=["pdf_path is required for process_pdf task"],
            )

        self.logger.info(f"Processing PDF: {pdf_path}")

        try:
            result = self._literature_processor.process_pdf(pdf_path)

            if self._literature_store:
                self._literature_store.add(result)

            if self._vector_store:
                self._index_literature_vectors(result)

            return AgentResponse(
                success=True,
                data={
                    "literature_id": result.get("id"),
                    "title": result.get("metadata", {}).title if hasattr(result.get("metadata"), "title") else None,
                    "chunk_count": len(result.get("text_chunks", [])),
                    "section_count": len(result.get("sections", [])),
                    "reference_count": len(result.get("references", [])),
                },
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                errors=[f"Failed to process PDF: {e}"],
            )

    def _process_directory(self, task: Dict[str, Any]) -> AgentResponse:
        directory_path = task.get("directory_path")
        if not directory_path:
            return AgentResponse(
                success=False,
                errors=["directory_path is required for process_directory task"],
            )

        self.logger.info(f"Processing directory: {directory_path}")

        try:
            results = self._literature_processor.process_directory(directory_path)

            if self._literature_store:
                for result in results:
                    self._literature_store.add(result)

            if self._vector_store:
                for result in results:
                    self._index_literature_vectors(result)

            return AgentResponse(
                success=True,
                data={
                    "processed_count": len(results),
                    "literature_ids": [r.get("id") for r in results],
                },
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                errors=[f"Failed to process directory: {e}"],
            )

    def _search_literature(self, task: Dict[str, Any]) -> AgentResponse:
        query = task.get("query", "")
        top_k = task.get("top_k", 10)
        filter_metadata = task.get("filter_metadata")

        if self._vector_store:
            results = self._vector_store.search(
                query=query,
                top_k=top_k,
                filter_metadata=filter_metadata,
            )
            return AgentResponse(
                success=True,
                data={
                    "query": query,
                    "results": results,
                    "result_count": len(results),
                },
            )
        elif self._literature_store:
            results = self._literature_store.search_by_keyword(query)
            return AgentResponse(
                success=True,
                data={
                    "query": query,
                    "results": results[:top_k],
                    "result_count": len(results[:top_k]),
                },
            )
        else:
            return AgentResponse(
                success=False,
                errors=["No vector store or literature store available for search"],
            )

    def _get_literature_info(self, task: Dict[str, Any]) -> AgentResponse:
        literature_id = task.get("literature_id")

        if not self._literature_store:
            return AgentResponse(
                success=False,
                errors=["Literature store not available"],
            )

        if literature_id:
            literature = self._literature_store.get(literature_id)
            if literature:
                return AgentResponse(
                    success=True,
                    data=literature.to_dict(),
                )
            else:
                return AgentResponse(
                    success=False,
                    errors=[f"Literature not found: {literature_id}"],
                )
        else:
            all_literatures = self._literature_store.get_all()
            return AgentResponse(
                success=True,
                data={
                    "total_count": len(all_literatures),
                    "literatures": [lit.to_dict() for lit in all_literatures],
                    "statistics": self._literature_store.get_statistics(),
                },
            )

    def _extract_summaries(self, task: Dict[str, Any]) -> AgentResponse:
        if not self._llm:
            return AgentResponse(
                success=False,
                errors=["LLM not available for summarization"],
            )

        text = task.get("text", "")
        max_length = task.get("max_length", 500)

        if not text:
            literature_id = task.get("literature_id")
            if literature_id and self._literature_store:
                literature = self._literature_store.get(literature_id)
                if literature:
                    text = literature.full_text[:10000]

        if not text:
            return AgentResponse(
                success=False,
                errors=["No text provided for summarization"],
            )

        system_template = """You are a scientific literature summarization expert. 
Your task is to create concise, accurate summaries of academic papers. 
Focus on:
1. Research objectives and questions
2. Methodology and experimental design
3. Key findings and results
4. Conclusions and implications

Keep the summary under {max_length} words and maintain scientific accuracy."""

        human_template = """Please summarize the following academic text:

{text}

Summary:"""

        prompt = self.create_prompt(system_template, human_template)

        response = self.invoke_llm(
            prompt,
            max_length=str(max_length),
            text=text,
        )

        return response

    def _index_literature_vectors(self, literature: Dict[str, Any]) -> None:
        if self._vector_store is None:
            return

        text_chunks = literature.get("text_chunks", [])
        literature_id = literature.get("id")

        texts = []
        metadatas = []
        chunk_indices = []

        for chunk in text_chunks:
            if hasattr(chunk, "text"):
                texts.append(chunk.text)
                metadatas.append(getattr(chunk, "metadata", {}))
                chunk_indices.append(getattr(chunk, "chunk_index", None))
            elif isinstance(chunk, dict):
                texts.append(chunk.get("text", ""))
                metadatas.append(chunk.get("metadata", {}))
                chunk_indices.append(chunk.get("chunk_index"))

        if texts:
            self._vector_store.add_batch(
                texts=texts,
                metadatas=metadatas,
                literature_ids=[literature_id] * len(texts),
                chunk_indices=chunk_indices,
            )

    @property
    def literature_store(self) -> Optional[LiteratureStore]:
        return self._literature_store

    @property
    def vector_store(self) -> Optional[VectorStore]:
        return self._vector_store
