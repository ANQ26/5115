import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ..tools import Logger, Utils


@dataclass
class PDFMetadata:
    title: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    year: Optional[int] = None
    doi: Optional[str] = None
    journal: Optional[str] = None
    abstract: Optional[str] = None
    keywords: List[str] = field(default_factory=list)
    total_pages: int = 0
    file_path: Optional[str] = None


class PDFParser:
    def __init__(self, logger: Optional[Logger] = None):
        self.logger = logger or Logger()
        self._try_import_pdf_libraries()

    def _try_import_pdf_libraries(self) -> None:
        try:
            import pdfplumber

            self._pdfplumber_available = True
            self._pdfplumber = pdfplumber
        except ImportError:
            self._pdfplumber_available = False
            self.logger.warning(
                "pdfplumber not installed. PDF parsing may be limited."
            )

        try:
            import pypdf

            self._pypdf_available = True
            self._pypdf = pypdf
        except ImportError:
            self._pypdf_available = False
            self.logger.warning(
                "pypdf not installed. Some PDF features may be unavailable."
            )

    def parse(self, pdf_path: Union[str, Path]) -> Dict[str, Any]:
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        result = {
            "metadata": PDFMetadata(),
            "text": "",
            "pages": [],
            "sections": [],
        }

        if self._pdfplumber_available:
            result = self._parse_with_pdfplumber(pdf_path)
        elif self._pypdf_available:
            result = self._parse_with_pypdf(pdf_path)
        else:
            raise ImportError(
                "No PDF parsing library available. Please install pdfplumber or pypdf."
            )

        result["metadata"].file_path = str(pdf_path)
        return result

    def _parse_with_pdfplumber(self, pdf_path: Path) -> Dict[str, Any]:
        result = {
            "metadata": PDFMetadata(),
            "text": "",
            "pages": [],
            "sections": [],
        }

        with self._pdfplumber.open(pdf_path) as pdf:
            result["metadata"].total_pages = len(pdf.pages)

            info = pdf.metadata
            if info:
                result["metadata"].title = info.get("Title")
                result["metadata"].authors = self._parse_authors(info.get("Author", ""))
                if info.get("CreationDate"):
                    year_match = re.search(r"D:(\d{4})", info.get("CreationDate", ""))
                    if year_match:
                        result["metadata"].year = int(year_match.group(1))

            full_text = []
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text() or ""
                full_text.append(page_text)
                result["pages"].append(
                    {"page_number": i + 1, "text": page_text, "width": page.width, "height": page.height}
                )

            result["text"] = "\n\n".join(full_text)

            result["metadata"].abstract = self._extract_abstract(result["text"])
            result["metadata"].keywords = Utils.extract_keywords(result["text"])
            result["sections"] = self._extract_sections(result["text"])

        return result

    def _parse_with_pypdf(self, pdf_path: Path) -> Dict[str, Any]:
        result = {
            "metadata": PDFMetadata(),
            "text": "",
            "pages": [],
            "sections": [],
        }

        reader = self._pypdf.PdfReader(pdf_path)
        result["metadata"].total_pages = len(reader.pages)

        info = reader.metadata
        if info:
            result["metadata"].title = info.get("/Title")
            result["metadata"].authors = self._parse_authors(info.get("/Author", ""))

        full_text = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            full_text.append(page_text)
            result["pages"].append({"page_number": i + 1, "text": page_text})

        result["text"] = "\n\n".join(full_text)

        result["metadata"].abstract = self._extract_abstract(result["text"])
        result["metadata"].keywords = Utils.extract_keywords(result["text"])
        result["sections"] = self._extract_sections(result["text"])

        return result

    def _parse_authors(self, author_string: str) -> List[str]:
        if not author_string:
            return []

        author_string = author_string.strip()
        delimiters = [",", ";", " and "]
        authors = [author_string]

        for delimiter in delimiters:
            if delimiter in author_string:
                authors = [a.strip() for a in author_string.split(delimiter) if a.strip()]
                break

        return authors

    def _extract_abstract(self, text: str) -> Optional[str]:
        abstract_patterns = [
            r"abstract[:\s]+(.+?)(?=\n\n|\n[1-9]\.|\n[A-Z]{2,})",
            r"Abstract[:\s]+(.+?)(?=\n\n|\n[1-9]\.|\n[A-Z]{2,})",
            r"ABSTRACT[:\s]+(.+?)(?=\n\n|\n[1-9]\.|\n[A-Z]{2,})",
        ]

        for pattern in abstract_patterns:
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if match:
                abstract = match.group(1).strip()
                abstract = re.sub(r"\s+", " ", abstract)
                return abstract

        return None

    def _extract_sections(self, text: str) -> List[Dict[str, Any]]:
        section_pattern = r"^(\d+(?:\.\d+)*)\s+([A-Z][A-Z\s]+[A-Z])\s*$"

        sections = []
        lines = text.split("\n")
        current_section = None
        current_content = []

        for line in lines:
            match = re.match(section_pattern, line.strip())
            if match:
                if current_section:
                    sections.append(
                        {
                            "section_number": current_section["number"],
                            "section_title": current_section["title"],
                            "content": "\n".join(current_content).strip(),
                        }
                    )

                current_section = {"number": match.group(1), "title": match.group(2)}
                current_content = []
            elif current_section:
                current_content.append(line)

        if current_section and current_content:
            sections.append(
                {
                    "section_number": current_section["number"],
                    "section_title": current_section["title"],
                    "content": "\n".join(current_content).strip(),
                }
            )

        return sections

    def extract_tables(self, pdf_path: Union[str, Path]) -> List[List[List[str]]]:
        pdf_path = Path(pdf_path)
        tables = []

        if not self._pdfplumber_available:
            self.logger.warning(
                "pdfplumber not installed. Cannot extract tables from PDF."
            )
            return tables

        with self._pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_tables = page.extract_tables()
                if page_tables:
                    tables.extend(page_tables)

        return tables

    def extract_images(self, pdf_path: Union[str, Path], output_dir: Union[str, Path]) -> List[str]:
        pdf_path = Path(pdf_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image_paths = []

        if not self._pypdf_available:
            self.logger.warning(
                "pypdf not installed. Cannot extract images from PDF."
            )
            return image_paths

        reader = self._pypdf.PdfReader(pdf_path)

        for page_idx, page in enumerate(reader.pages):
            if "/XObject" in page.resources:
                xobjects = page.resources["/XObject"]
                for obj_name in xobjects:
                    obj = xobjects[obj_name]
                    if obj["/Subtype"] == "/Image":
                        try:
                            data = obj.get_data()
                            ext = self._get_image_extension(obj)
                            image_path = output_dir / f"page_{page_idx + 1}_{obj_name[1:]}{ext}"

                            with open(image_path, "wb") as f:
                                f.write(data)

                            image_paths.append(str(image_path))
                        except Exception as e:
                            self.logger.warning(f"Failed to extract image {obj_name}: {e}")

        return image_paths

    def _get_image_extension(self, obj) -> str:
        filter_type = obj.get("/Filter", "")
        if filter_type == "/DCTDecode":
            return ".jpg"
        elif filter_type == "/JPXDecode":
            return ".jp2"
        elif filter_type == "/CCITTFaxDecode":
            return ".tiff"
        return ".png"
