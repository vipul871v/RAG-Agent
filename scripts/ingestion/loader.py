import csv
import json
import warnings
from pathlib import Path

import pymupdf
from docx import Document as WordDocument
from pptx import Presentation
from openpyxl import load_workbook
from bs4 import BeautifulSoup

from langchain_core.documents import Document
from scripts.config.config import Config


class DocumentLoader:

    def __init__(self):
        self.path = Path(Config().DOCUMENTS_PATH)

    def document_loader(self) -> list[Document]:

        if not self.path.exists():
            raise FileNotFoundError(f"File not found: {self.path}")

        if self.path.is_file():
            files = [self.path]
        elif self.path.is_dir():
            files = sorted(p for p in self.path.rglob("*") if p.is_file())
        else:
            raise ValueError(f"Invalid path: {self.path}")

        documents = []
        unsupported = []

        for file_path in files:

            extension = file_path.suffix.lower()

            loaders = {
                ".pdf": self._load_pdf,
                ".txt": self._load_text,
                ".md": self._load_text,
                ".docx": self._load_docx,
                ".csv": self._load_csv,
                ".xlsx": self._load_excel,
                ".pptx": self._load_pptx,
                ".html": self._load_html,
                ".json": self._load_json,
            }

            loader = loaders.get(extension)

            if loader is None:
                unsupported.append(file_path)
                continue

            documents.extend(loader(file_path))

        if unsupported:
            warnings.warn(
                f"Skipped unsupported files: {unsupported}"
            )

        return documents

    def _metadata(self, path, **extra):

        return {
            "source": str(path),
            "file_type": path.suffix.lower().lstrip("."),
            **extra
        }

    def _load_pdf(self, path):

        documents = []

        with pymupdf.open(path) as pdf:

            for page_num, page in enumerate(pdf, start=1):

                text = page.get_text("text").strip()

                if text:
                    documents.append(
                        Document(
                            page_content=text,
                            metadata=self._metadata(path, page=page_num)
                        )
                    )

        return documents

    def _load_text(self, path):

        text = path.read_text(encoding="utf-8-sig").strip()

        if not text:
            return []

        return [
            Document(
                page_content=text,
                metadata=self._metadata(path)
            )
        ]

    def _load_docx(self, path):

        word_doc = WordDocument(str(path))

        content = [
            paragraph.text
            for paragraph in word_doc.paragraphs
            if paragraph.text.strip()
        ]

        for table in word_doc.tables:
            for row in table.rows:
                content.append(
                    " | ".join(cell.text.strip() for cell in row.cells)
                )

        text = "\n".join(content)

        return [
            Document(
                page_content=text,
                metadata=self._metadata(path)
            )
        ] if text.strip() else []

    def _load_csv(self, path):

        documents = []

        with path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row_num, row in enumerate(reader, start=1):

                text = "\n".join(
                    f"{key}: {value}"
                    for key, value in row.items()
                    if value is not None
                )

                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata=self._metadata(
                                path,
                                row=row_num
                            )
                        )
                    )

        return documents

    def _load_excel(self, path):

        documents = []

        workbook = load_workbook(
            path,
            read_only=True,
            data_only=True
        )

        try:
            for sheet in workbook.worksheets:

                rows = []

                for row in sheet.iter_rows(values_only=True):
                    values = [
                        str(value)
                        for value in row
                        if value is not None
                    ]

                    if values:
                        rows.append(" | ".join(values))

                text = "\n".join(rows)

                if text:
                    documents.append(
                        Document(
                            page_content=text,
                            metadata=self._metadata(
                                path,
                                sheet=sheet.title
                            )
                        )
                    )
        finally:
            workbook.close()

        return documents

    def _load_pptx(self, path):

        presentation = Presentation(str(path))
        documents = []

        for slide_num, slide in enumerate(
            presentation.slides,
            start=1
        ):

            content = []

            for shape in slide.shapes:

                if shape.has_text_frame and shape.text.strip():
                    content.append(shape.text)

                if shape.has_table:
                    for row in shape.table.rows:
                        content.append(
                            " | ".join(
                                cell.text.strip()
                                for cell in row.cells
                            )
                        )

            text = "\n".join(content)

            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata=self._metadata(
                            path,
                            slide=slide_num
                        )
                    )
                )

        return documents

    def _load_html(self, path):

        html = path.read_text(encoding="utf-8-sig")

        soup = BeautifulSoup(html, "html.parser")

        for element in soup(["script", "style"]):
            element.decompose()

        text = soup.get_text(separator="\n", strip=True)

        return [
            Document(
                page_content=text,
                metadata=self._metadata(path)
            )
        ] if text else []

    def _load_json(self, path):

        with path.open("r", encoding="utf-8-sig") as file:
            data = json.load(file)

        text = json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        )

        return [
            Document(
                page_content=text,
                metadata=self._metadata(path)
            )
        ]