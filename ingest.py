from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import (
    DirectoryLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient


load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "research_documents")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 120


def create_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def load_documents(folder: Path) -> list[Document]:
    documents: list[Document] = []

    loader_configs = [
        ("**/*.pdf", PyPDFLoader, {}),
        ("**/*.txt", TextLoader, {"autodetect_encoding": True}),
        ("**/*.md", TextLoader, {"autodetect_encoding": True}),
        ("**/*.docx", Docx2txtLoader, {}),
    ]

    for glob_pattern, loader_class, loader_kwargs in loader_configs:
        loader = DirectoryLoader(
            str(folder),
            glob=glob_pattern,
            loader_cls=loader_class,
            loader_kwargs=loader_kwargs,
            show_progress=True,
            use_multithreading=True,
            silent_errors=True,
        )
        documents.extend(loader.load())

    return documents


def get_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def add_metadata(documents: list[Document]) -> list[Document]:
    for document in documents:
        source_path = Path(document.metadata.get("source", "unknown"))

        document.metadata["source"] = str(source_path.resolve())
        document.metadata["filename"] = source_path.name
        document.metadata["extension"] = source_path.suffix.lower()

        if source_path.exists() and source_path.is_file():
            document.metadata["file_hash"] = get_file_sha256(source_path)
        else:
            document.metadata["file_hash"] = "unknown"

    return documents


def make_chunk_id(document: Document, number: int) -> str:
    source = str(document.metadata.get("source", "unknown"))
    file_hash = str(document.metadata.get("file_hash", "unknown"))
    page = str(document.metadata.get("page", ""))

    content_hash = hashlib.sha256(
        document.page_content.encode("utf-8", errors="ignore")
    ).hexdigest()

    raw = f"{source}|{file_hash}|{page}|{number}|{content_hash}"

    # UUID v5 este determinist și este acceptat ca Point ID de Qdrant.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))


def qdrant_collection_exists(
    client: QdrantClient,
    collection_name: str,
) -> bool:
    try:
        return client.collection_exists(collection_name)
    except AttributeError:
        collections = client.get_collections().collections
        return any(item.name == collection_name for item in collections)


def main() -> None:
    if not DOCUMENTS_DIR.exists():
        DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Am creat folderul: {DOCUMENTS_DIR}")
        print("Pune PDF, TXT, MD sau DOCX în el, apoi rulează din nou.")
        return

    raw_documents = load_documents(DOCUMENTS_DIR)

    if not raw_documents:
        print(f"Nu există documente suportate în: {DOCUMENTS_DIR}")
        print("Formate acceptate: PDF, TXT, MD, DOCX.")
        return

    raw_documents = add_metadata(raw_documents)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(raw_documents)

    if not chunks:
        print("Nu au rezultat chunk-uri indexabile.")
        return

    ids = [
        make_chunk_id(chunk, index)
        for index, chunk in enumerate(chunks)
    ]

    print(f"Documente citite: {len(raw_documents)}")
    print(f"Chunk-uri produse: {len(chunks)}")
    print(f"Embeddings: {EMBEDDING_MODEL}")
    print(f"Qdrant URL: {QDRANT_URL}")
    print(f"Colecție: {COLLECTION}")

    embeddings = create_embeddings()
    client = QdrantClient(url=QDRANT_URL)

    if qdrant_collection_exists(client, COLLECTION):
        print("Colecția există: actualizez/adaug chunk-uri...")

        vectorstore = QdrantVectorStore.from_existing_collection(
            embedding=embeddings,
            collection_name=COLLECTION,
            url=QDRANT_URL,
        )

        vectorstore.add_documents(chunks, ids=ids)
    else:
        print("Colecția nu există: o creez și indexez documentele...")

        QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=COLLECTION,
            url=QDRANT_URL,
            ids=ids,
        )

    info = client.get_collection(COLLECTION)

    print("\nIndexare finalizată cu succes.")
    print(f"Total vectori în '{COLLECTION}': {info.points_count}")
    print("Dashboard: http://localhost:6333/dashboard")


if __name__ == "__main__":
    main()