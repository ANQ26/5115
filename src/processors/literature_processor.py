import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ..tools import Config, Logger, Utils
from .pdf_parser import PDFParser, PDFMetadata


@dataclass
class TextChunk:
    id: str
    text: str
    chunk_index: int
    literature_id: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None


@dataclass
class LiteratureSection:
    section_number: str
    section_title: str
    content: str
    text_chunks: List[TextChunk] = field(default_factory=list)


class LiteratureProcessor:
    def __init__(
        self,
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
        pdf_parser: Optional[PDFParser] = None,
    ):
        self.config = config or Config()
        self.logger = logger or Logger()
        self.pdf_parser = pdf_parser or PDFParser(logger=self.logger)

    def process_pdf(
        self, pdf_path: Union[str, Path]
    ) -> Dict[str, Any]:
        pdf_path = Path(pdf_path)
        self.logger.info(f"Processing PDF: {pdf_path}")

        parse_result = self.pdf_parser.parse(pdf_path)

        metadata = parse_result["metadata"]
        full_text = parse_result["text"]
        sections = parse_result["sections"]

        literature_id = Utils.generate_id("lit")

        text_chunks = self._chunk_text(
            full_text,
            self.config.literature.text_chunk_size,
            self.config.literature.text_chunk_overlap,
            literature_id,
        )

        processed_sections = []
        for section in sections:
            section_chunks = self._chunk_text(
                section["content"],
                self.config.literature.text_chunk_size,
                self.config.literature.text_chunk_overlap,
                literature_id,
            )
            processed_sections.append(
                LiteratureSection(
                    section_number=section["section_number"],
                    section_title=section["section_title"],
                    content=section["content"],
                    text_chunks=section_chunks,
                )
            )

        result = {
            "id": literature_id,
            "metadata": metadata,
            "full_text": full_text,
            "text_chunks": text_chunks,
            "sections": processed_sections,
            "references": Utils.extract_references(full_text),
            "processed_at": Utils.timestamp(),
        }

        self.logger.info(f"Successfully processed literature: {literature_id}")
        return result

    def process_directory(
        self, directory_path: Union[str, Path]
    ) -> List[Dict[str, Any]]:
        directory_path = Path(directory_path)
        self.logger.info(f"Processing directory: {directory_path}")

        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        processed_literatures = []

        for file_path in directory_path.iterdir():
            if file_path.suffix.lower() in self.config.literature.supported_formats:
                try:
                    if file_path.suffix.lower() == ".pdf":
                        processed = self.process_pdf(file_path)
                    else:
                        processed = self.process_text_file(file_path)
                    processed_literatures.append(processed)
                except Exception as e:
                    self.logger.error(f"Failed to process {file_path}: {e}")

        self.logger.info(f"Processed {len(processed_literatures)} documents")
        return processed_literatures

    def process_text_file(
        self, text_path: Union[str, Path]
    ) -> Dict[str, Any]:
        text_path = Path(text_path)
        self.logger.info(f"Processing text file: {text_path}")

        with open(text_path, "r", encoding="utf-8") as f:
            full_text = f.read()

        literature_id = Utils.generate_id("lit")

        metadata = PDFMetadata(
            title=text_path.stem,
            file_path=str(text_path),
            total_pages=1,
        )

        text_chunks = self._chunk_text(
            full_text,
            self.config.literature.text_chunk_size,
            self.config.literature.text_chunk_overlap,
            literature_id,
        )

        result = {
            "id": literature_id,
            "metadata": metadata,
            "full_text": full_text,
            "text_chunks": text_chunks,
            "sections": [],
            "references": Utils.extract_references(full_text),
            "processed_at": Utils.timestamp(),
        }

        self.logger.info(f"Successfully processed literature: {literature_id}")
        return result

    def _chunk_text(
        self,
        text: str,
        chunk_size: int,
        chunk_overlap: int,
        literature_id: str,
    ) -> List[TextChunk]:
        text = Utils.clean_text(text)
        raw_chunks = Utils.chunk_text(text, chunk_size, chunk_overlap)

        text_chunks = []
        for i, chunk_text in enumerate(raw_chunks):
            chunk = TextChunk(
                id=Utils.generate_id(f"chunk_{literature_id}"),
                text=chunk_text,
                chunk_index=i,
                literature_id=literature_id,
                metadata={
                    "word_count": len(chunk_text.split()),
                    "char_count": len(chunk_text),
                },
            )
            text_chunks.append(chunk)

        return text_chunks

    def extract_citations(self, text: str) -> List[Dict[str, Any]]:
        citations = []

        in_text_patterns = [
            r"\(([A-Za-z]+(?:\s+et\s+al\.)?,\s+\d{4})\)",
            r"\[(\d+)\]",
            r"([A-Za-z]+)\s+\((\d{4})\)",
        ]

        for pattern in in_text_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                citations.append({
                    "text": match.group(0),
                    "start": match.start(),
                    "end": match.end(),
                    "type": "in_text",
                })

        return citations

    def extract_equations(self, text: str) -> List[Dict[str, Any]]:
        equations = []

        equation_patterns = [
            r"\$([^$]+)\$",
            r"\\\(([^)]+)\\\)",
            r"\\\[([^]]+)\\\]",
        ]

        for pattern in equation_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                equations.append({
                    "equation": match.group(1),
                    "start": match.start(),
                    "end": match.end(),
                })

        return equations

    def extract_figures_and_tables(self, text: str) -> Dict[str, List[Dict[str, Any]]]:
        figures = []
        tables = []

        figure_pattern = r"(?:Figure|Fig\.)\s*(\d+)[.:]\s*([^\n]+)"
        table_pattern = r"(?:Table)\s*(\d+)[.:]\s*([^\n]+)"

        for match in re.finditer(figure_pattern, text, re.IGNORECASE):
            figures.append({
                "number": match.group(1),
                "caption": match.group(2).strip(),
                "start": match.start(),
                "end": match.end(),
            })

        for match in re.finditer(table_pattern, text, re.IGNORECASE):
            tables.append({
                "number": match.group(1),
                "caption": match.group(2).strip(),
                "start": match.start(),
                "end": match.end(),
            })

        return {"figures": figures, "tables": tables}
