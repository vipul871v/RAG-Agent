import os
from pathlib import Path


class Config:
    DOCUMENTS_PATH = os.environ.get(
        "DOCUMENTS_PATH",
        str(Path(__file__).resolve().parents[2] / "documents")
    )