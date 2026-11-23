"""
Shared configuration for the Parrotly RAG application.

Defines storage paths and local language model settings.
"""

import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

MAX_FILES_PER_UPLOAD = 5
MAX_LIBRARY_FILES = 20


# Storage paths
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"

INDEX_PATH = STORAGE_DIR / "index.faiss"
CHUNKS_PATH = STORAGE_DIR / "chunks.pkl"


# Model settings
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434",
)

EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
GEN_MODEL = os.getenv("GEN_MODEL", "llama3.1:8b")


# Conversation settings
MAX_HISTORY_TURNS = 4