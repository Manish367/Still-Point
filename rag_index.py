import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import urllib.error
import urllib.request
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import cohere
import httpx2
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException


ROOT = Path(__file__).resolve().parent
COHERE_EMBED_MODEL = (
    os.getenv("COHERE_EMBED_MODEL", "").strip() or "embed-v4.0"
)
COHERE_RERANK_MODEL = (
    os.getenv("COHERE_RERANK_MODEL", "").strip() or "rerank-v4.0-fast"
)
GEMINI_EMBEDDING_MODEL = (
    os.getenv("GEMINI_EMBEDDING_MODEL", "").strip() or "gemini-embedding-001"
)
GEMINI_EMBEDDING_DIMENSIONS = 768
COHERE_EMBEDDING_DIMENSIONS = 1024
GEMINI_EMBEDDING_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_EMBEDDING_TIMEOUT = 60
COHERE_TIMEOUT = 60
COHERE_BATCH_SIZE = 96
GEMINI_BATCH_SIZE = 100
RERANK_CANDIDATE_LIMIT = 20
LOGGER = logging.getLogger("stillpoint")

QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip()
QDRANT_PATH = Path(
    os.getenv("QDRANT_PATH", str(ROOT / "data" / "qdrant"))
).resolve()

PROVIDER_CONFIG = {
    "cohere": {
        "dimensions": COHERE_EMBEDDING_DIMENSIONS,
    },
    "gemini": {
        "dimensions": GEMINI_EMBEDDING_DIMENSIONS,
    },
}


class RetrievalProviderError(Exception):
    pass


_CLIENT_LOCK = threading.RLock()
_INDEX_LOCK = threading.RLock()
_QDRANT_CLIENT: QdrantClient | None = None


def _connect_index_state(database_path: Path):
    return sqlite3.connect(database_path, timeout=5)


def initialize_index_state(database_path: Path):
    database_path.parent.mkdir(exist_ok=True)
    with closing(_connect_index_state(database_path)) as connection:
        with connection:
            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(rag_index_documents)"
                ).fetchall()
            }
            if columns and "model" not in columns:
                connection.execute(
                    """
                    ALTER TABLE rag_index_documents
                    ADD COLUMN model TEXT NOT NULL DEFAULT ''
                    """
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_index_documents (
                    doc_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (doc_id, provider)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_known_documents (
                    doc_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL
                )
                """
            )


def has_indexed_provider(
    database_path: Path,
    provider: str,
    model: str,
    tenant_id: str | None = None,
) -> bool:
    if not database_path.exists():
        return False
    try:
        with closing(_connect_index_state(database_path)) as connection:
            if tenant_id is None:
                row = connection.execute(
                    """
                    SELECT 1 FROM rag_index_documents
                    WHERE provider = ? AND model = ?
                    LIMIT 1
                    """,
                    (provider, model),
                ).fetchone()
            else:
                tenant_prefix = f"{tenant_id}:"
                row = connection.execute(
                    """
                    SELECT 1 FROM rag_index_documents
                    WHERE provider = ? AND model = ?
                      AND substr(doc_id, 1, ?) = ?
                    LIMIT 1
                    """,
                    (provider, model, len(tenant_prefix), tenant_prefix),
                ).fetchone()
    except sqlite3.OperationalError as error:
        if any(
            detail in str(error).casefold()
            for detail in ("no such table", "no such column")
        ):
            return False
        raise
    return row is not None


def _get_qdrant_client() -> QdrantClient:
    global _QDRANT_CLIENT
    with _CLIENT_LOCK:
        if _QDRANT_CLIENT is None:
            if QDRANT_URL:
                options: dict[str, Any] = {"url": QDRANT_URL}
                if QDRANT_API_KEY:
                    options["api_key"] = QDRANT_API_KEY
                _QDRANT_CLIENT = QdrantClient(**options)
            else:
                QDRANT_PATH.mkdir(parents=True, exist_ok=True)
                # All local Qdrant operations use _INDEX_LOCK, so sharing its
                # SQLite connection across worker threads is serialized.
                _QDRANT_CLIENT = QdrantClient(
                    path=str(QDRANT_PATH),
                    force_disable_check_same_thread=True,
                )
        return _QDRANT_CLIENT


def close_qdrant_client():
    global _QDRANT_CLIENT
    with _INDEX_LOCK, _CLIENT_LOCK:
        if _QDRANT_CLIENT is not None:
            _QDRANT_CLIENT.close()
            _QDRANT_CLIENT = None


def _collection_name(provider: str, model: str | None = None) -> str:
    if model is None:
        model = _default_model(provider)
    model_slug = re.sub(r"[^a-z0-9]+", "_", model.casefold()).strip("_")
    return f"stillpoint_{provider}_{model_slug}"


def _default_model(provider: str) -> str:
    return {
        "cohere": COHERE_EMBED_MODEL,
        "gemini": GEMINI_EMBEDDING_MODEL,
    }[provider]


def _ensure_collection(provider: str, model: str | None = None):
    client = _get_qdrant_client()
    collection_name = _collection_name(provider, model)
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=int(PROVIDER_CONFIG[provider]["dimensions"]),
                distance=models.Distance.COSINE,
            ),
        )
    return client


def _delete_document_vectors(
    provider: str,
    doc_id: str,
    model: str | None = None,
):
    if not QDRANT_URL and not QDRANT_PATH.exists():
        return
    client = _get_qdrant_client()
    collection_name = _collection_name(provider, model)
    if not client.collection_exists(collection_name):
        return
    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            )
        ),
        wait=True,
    )


@lru_cache(maxsize=4)
def _cohere_client(api_key: str) -> cohere.ClientV2:
    return cohere.ClientV2(api_key=api_key, timeout=COHERE_TIMEOUT)


def _embed_cohere(
    texts: list[str],
    api_key: str,
    model: str,
    input_type: str,
) -> list[list[float]]:
    try:
        response = _cohere_client(api_key).embed(
            model=model,
            texts=texts,
            input_type=input_type,
            output_dimension=COHERE_EMBEDDING_DIMENSIONS,
            embedding_types=["float"],
        )
    except (cohere.core.api_error.ApiError, httpx2.HTTPError, TimeoutError) as error:
        raise RetrievalProviderError(f"Cohere embedding request failed: {error}") from error

    vectors = response.embeddings.float
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise RetrievalProviderError("Cohere returned an invalid embedding response.")
    return [list(map(float, vector)) for vector in vectors]


def _embed_gemini(
    texts: list[str],
    api_key: str,
    task_type: str,
    model: str = GEMINI_EMBEDDING_MODEL,
) -> list[list[float]]:
    payload = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
                "outputDimensionality": GEMINI_EMBEDDING_DIMENSIONS,
            }
            for text in texts
        ]
    }
    request = urllib.request.Request(
        f"{GEMINI_EMBEDDING_URL}/{model}:batchEmbedContents",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
    )
    try:
        with urllib.request.urlopen(
            request, timeout=GEMINI_EMBEDDING_TIMEOUT
        ) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        try:
            error_body = json.loads(detail)
            provider_error = (
                error_body.get("error") if isinstance(error_body, dict) else None
            )
            if (
                isinstance(provider_error, dict)
                and isinstance(provider_error.get("message"), str)
            ):
                detail = provider_error["message"]
        except json.JSONDecodeError:
            pass
        raise RetrievalProviderError(
            f"Gemini embedding API returned HTTP {error.code}: {detail}"
        ) from error
    except TimeoutError as error:
        raise RetrievalProviderError("Gemini embedding request timed out.") from error
    except urllib.error.URLError as error:
        raise RetrievalProviderError(
            f"Could not reach the Gemini embedding API ({error.reason})."
        ) from error
    except json.JSONDecodeError as error:
        raise RetrievalProviderError(
            "Gemini returned an invalid embedding response."
        ) from error

    embeddings = result.get("embeddings") if isinstance(result, dict) else None
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise RetrievalProviderError("Gemini returned an invalid embedding response.")
    vectors = [
        item.get("values")
        for item in embeddings
        if isinstance(item, dict)
    ]
    if len(vectors) != len(texts) or any(
        not isinstance(vector, list) for vector in vectors
    ):
        raise RetrievalProviderError("Gemini returned an invalid embedding response.")
    return [list(map(float, vector)) for vector in vectors]


def _provider_settings(
    cohere_api_key: str,
    gemini_api_key: str,
    gemini_enabled: bool,
) -> dict[str, dict[str, Any]]:
    providers = {}
    if cohere_api_key:
        providers["cohere"] = {
            "api_key": cohere_api_key,
            "model": COHERE_EMBED_MODEL,
            "batch_size": COHERE_BATCH_SIZE,
        }
    if gemini_enabled and gemini_api_key:
        providers["gemini"] = {
            "api_key": gemini_api_key,
            "model": GEMINI_EMBEDDING_MODEL,
            "batch_size": GEMINI_BATCH_SIZE,
        }
    return providers


def _document_hash(name: str, text: str) -> str:
    digest = hashlib.sha256()
    digest.update(name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def _normalize_documents(documents: list[dict[str, Any]]):
    normalized = {}
    for document in documents:
        if not isinstance(document, dict):
            continue
        name = document.get("name")
        text = document.get("text")
        doc_id = document.get("id") or name
        chunks = document.get("chunks")
        if (
            not isinstance(doc_id, (str, int))
            or not isinstance(name, str)
            or not isinstance(text, str)
            or not isinstance(chunks, list)
        ):
            continue
        chunk_texts = [chunk for chunk in chunks if isinstance(chunk, str) and chunk]
        normalized[str(doc_id)] = {
            "name": name,
            "text": text,
            "content_hash": _document_hash(name, text),
            "chunks": chunk_texts,
            "tenant_id": document.get("tenant_id"),
        }
    return normalized


def _embed_batches(
    provider: str,
    texts: list[str],
    api_key: str,
    model: str,
    batch_size: int,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[list[float]]:
    vectors = []
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset : offset + batch_size]
        if provider == "cohere":
            vectors.extend(
                _embed_cohere(batch, api_key, model, "search_document")
            )
        else:
            vectors.extend(_embed_gemini(batch, api_key, task_type, model))
    return vectors


def _index_document(
    provider: str,
    doc_id: str,
    document: dict[str, Any],
    settings: dict[str, Any],
    tenant_id: str | None = None,
):
    chunks = document["chunks"]
    if not chunks:
        return
    vectors = _embed_batches(
        provider,
        chunks,
        settings["api_key"],
        settings["model"],
        settings["batch_size"],
    )
    model = settings["model"]
    client = _ensure_collection(provider, model)
    points = []
    for index, (text, vector) in enumerate(zip(chunks, vectors)):
        if len(vector) != int(PROVIDER_CONFIG[provider]["dimensions"]):
            raise RetrievalProviderError(
                f"{provider} returned embeddings with an unexpected dimension."
            )
        point_id = str(uuid5(NAMESPACE_URL, f"stillpoint:{provider}:{doc_id}:{index}"))
        payload = {
            "doc_id": doc_id,
            "name": document["name"],
            "text": text,
            "chunk_index": index,
            "content_hash": document["content_hash"],
            "embedding_model": model,
        }
        if tenant_id is not None:
            payload["tenant_id"] = tenant_id
        points.append(
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload=payload,
            )
        )
    client.upsert(
        collection_name=_collection_name(provider, model),
        points=points,
        wait=True,
    )


def sync_document_index(
    documents: list[dict[str, Any]],
    database_path: Path,
    cohere_api_key: str = "",
    gemini_api_key: str = "",
    gemini_enabled: bool = True,
    tenant_id: str | None = None,
) -> dict[str, Any]:
    normalized = _normalize_documents(documents)
    settings = _provider_settings(
        cohere_api_key,
        gemini_api_key,
        gemini_enabled,
    )
    summary = {"indexed": 0, "removed": 0, "failedProviders": []}
    initialize_index_state(database_path)

    with _INDEX_LOCK, closing(_connect_index_state(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        if tenant_id is None:
            known_rows = connection.execute(
                "SELECT doc_id, content_hash FROM rag_known_documents"
            ).fetchall()
            index_rows = connection.execute(
                """
                SELECT doc_id, provider, model, content_hash
                FROM rag_index_documents
                """
            ).fetchall()
        else:
            tenant_prefix = f"{tenant_id}:"
            known_rows = connection.execute(
                """
                SELECT doc_id, content_hash FROM rag_known_documents
                WHERE substr(doc_id, 1, ?) = ?
                """,
                (len(tenant_prefix), tenant_prefix),
            ).fetchall()
            index_rows = connection.execute(
                """
                SELECT doc_id, provider, model, content_hash
                FROM rag_index_documents
                WHERE substr(doc_id, 1, ?) = ?
                """,
                (len(tenant_prefix), tenant_prefix),
            ).fetchall()
        known_hashes = {row["doc_id"]: row["content_hash"] for row in known_rows}
        indexed_hashes = {
            (row["doc_id"], row["provider"]): {
                "model": row["model"],
                "content_hash": row["content_hash"],
            }
            for row in index_rows
        }

        removed_ids = set(known_hashes) - set(normalized)
        successfully_removed = set()
        for doc_id in removed_ids:
            try:
                for provider in PROVIDER_CONFIG:
                    existing_index = indexed_hashes.get((doc_id, provider))
                    models_to_delete = (
                        {existing_index["model"]} if existing_index else set()
                    )
                    models_to_delete.add(
                        settings.get(provider, {}).get("model")
                        or _default_model(provider)
                    )
                    for model in models_to_delete:
                        _delete_document_vectors(provider, doc_id, model)
            except (
                ApiException,
                ResponseHandlingException,
                httpx2.HTTPError,
            ) as error:
                LOGGER.warning(
                    "Could not remove vectors for deleted source id=%s: %s",
                    doc_id,
                    error,
                )
                continue
            successfully_removed.add(doc_id)
            summary["removed"] += 1

        with connection:
            for doc_id in successfully_removed:
                connection.execute(
                    "DELETE FROM rag_index_documents WHERE doc_id = ?",
                    (doc_id,),
                )
                connection.execute(
                    "DELETE FROM rag_known_documents WHERE doc_id = ?",
                    (doc_id,),
                )
        indexed_hashes = {
            key: value
            for key, value in indexed_hashes.items()
            if key[0] not in successfully_removed
        }

        for provider, provider_settings in settings.items():
            model = provider_settings["model"]
            if not any(
                indexed_provider == provider and index["model"] == model
                for (_, indexed_provider), index in indexed_hashes.items()
            ):
                continue
            try:
                collection_exists = _get_qdrant_client().collection_exists(
                    _collection_name(provider, model)
                )
            except (
                ApiException,
                ResponseHandlingException,
                httpx2.HTTPError,
            ) as error:
                LOGGER.warning(
                    "Could not verify the retrieval collection (provider=%s): %s",
                    provider,
                    error,
                )
                if provider not in summary["failedProviders"]:
                    summary["failedProviders"].append(provider)
                continue
            if not collection_exists:
                with connection:
                    connection.execute(
                        """
                        DELETE FROM rag_index_documents
                        WHERE provider = ? AND model = ?
                        """,
                        (provider, model),
                    )
                indexed_hashes = {
                    key: value
                    for key, value in indexed_hashes.items()
                    if key[1] != provider or value["model"] != model
                }

        for doc_id, document in normalized.items():
            is_changed = known_hashes.get(doc_id) != document["content_hash"]
            for provider in PROVIDER_CONFIG:
                existing_index = indexed_hashes.get((doc_id, provider))
                existing_hash = (
                    existing_index["content_hash"] if existing_index else None
                )
                existing_model = (
                    existing_index["model"] if existing_index else None
                )
                is_active = provider in settings
                current_model = (
                    settings[provider]["model"] if is_active else None
                )
                if (
                    not is_changed
                    and existing_hash == document["content_hash"]
                    and existing_model == current_model
                ):
                    continue
                if not is_changed and not is_active:
                    continue
                if not is_active and existing_hash is None:
                    continue

                try:
                    models_to_delete = {
                        model
                        for model in (existing_model, current_model)
                        if model is not None
                    }
                    for model in models_to_delete:
                        _delete_document_vectors(provider, doc_id, model)
                    if is_active and document["chunks"]:
                        _index_document(
                            provider,
                            doc_id,
                            document,
                            settings[provider],
                            tenant_id=tenant_id,
                        )
                    with connection:
                        if is_active and document["chunks"]:
                            connection.execute(
                                """
                                INSERT INTO rag_index_documents
                                    (doc_id, provider, model, content_hash, chunk_count)
                                VALUES (?, ?, ?, ?, ?)
                                ON CONFLICT(doc_id, provider) DO UPDATE SET
                                    model = excluded.model,
                                    content_hash = excluded.content_hash,
                                    chunk_count = excluded.chunk_count,
                                    updated_at = CURRENT_TIMESTAMP
                                """,
                                (
                                    doc_id,
                                    provider,
                                    current_model,
                                    document["content_hash"],
                                    len(document["chunks"]),
                                ),
                            )
                            summary["indexed"] += 1
                        else:
                            connection.execute(
                                """
                                DELETE FROM rag_index_documents
                                WHERE doc_id = ? AND provider = ?
                                """,
                                (doc_id, provider),
                            )
                except (
                    RetrievalProviderError,
                    ApiException,
                    ResponseHandlingException,
                    httpx2.HTTPError,
                ) as error:
                    LOGGER.warning(
                        "Could not update retrieval index (provider=%s source=%s): %s",
                        provider,
                        doc_id,
                        error,
                    )
                    if provider not in summary["failedProviders"]:
                        summary["failedProviders"].append(provider)

            with connection:
                connection.execute(
                    """
                    INSERT INTO rag_known_documents (doc_id, content_hash)
                    VALUES (?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        content_hash = excluded.content_hash
                    """,
                    (doc_id, document["content_hash"]),
                )

    return summary


def _search_provider(
    provider: str,
    query: str,
    source_id: str | None,
    settings: dict[str, Any],
    tenant_id: str | None = None,
):
    client = _get_qdrant_client()
    collection_name = _collection_name(provider, settings["model"])
    if not client.collection_exists(collection_name):
        return []

    if provider == "cohere":
        query_vectors = _embed_cohere(
            [query],
            settings["api_key"],
            settings["model"],
            "search_query",
        )
    else:
        query_vectors = _embed_gemini(
            [query],
            settings["api_key"],
            "RETRIEVAL_QUERY",
            settings["model"],
        )

    conditions = []
    if tenant_id is not None:
        conditions.append(
            models.FieldCondition(
                key="tenant_id",
                match=models.MatchValue(value=tenant_id),
            )
        )
    if source_id is not None:
        conditions.append(
            models.FieldCondition(
                key="doc_id",
                match=models.MatchValue(value=source_id),
            )
        )
    query_filter = models.Filter(must=conditions) if conditions else None
    response = client.query_points(
        collection_name=collection_name,
        query=query_vectors[0],
        query_filter=query_filter,
        limit=RERANK_CANDIDATE_LIMIT,
        with_payload=True,
    )
    passages = []
    for point in response.points:
        payload = point.payload
        if not isinstance(payload, dict):
            continue
        doc_id = payload.get("doc_id")
        name = payload.get("name")
        text = payload.get("text")
        if not isinstance(doc_id, str) or not isinstance(name, str) or not isinstance(text, str):
            continue
        passages.append(
            {
                "doc": {"id": doc_id, "name": name},
                "text": text,
                "chunk_index": payload.get("chunk_index", 0),
            }
        )
    return passages


def search_dense(
    query: str,
    source_id: str | None,
    database_path: Path,
    cohere_api_key: str = "",
    gemini_api_key: str = "",
    gemini_enabled: bool = True,
    tenant_id: str | None = None,
) -> list[dict[str, Any]]:
    providers = _provider_settings(
        cohere_api_key,
        gemini_api_key,
        gemini_enabled,
    )
    results = []
    with _INDEX_LOCK:
        for provider in ("cohere", "gemini"):
            settings = providers.get(provider)
            if not settings or not has_indexed_provider(
                database_path,
                provider,
                settings["model"],
                tenant_id=tenant_id,
            ):
                continue
            try:
                results.extend(
                    _search_provider(
                        provider,
                        query,
                        source_id,
                        settings,
                        tenant_id=tenant_id,
                    )
                )
            except (
                RetrievalProviderError,
                ApiException,
                ResponseHandlingException,
                httpx2.HTTPError,
            ) as error:
                LOGGER.warning(
                    "Dense retrieval failed (provider=%s); trying remaining retrieval methods: %s",
                    provider,
                    error,
                )
    return results


def rerank_cohere(
    query: str,
    passages: list[dict[str, Any]],
    api_key: str,
    model: str = COHERE_RERANK_MODEL,
) -> list[dict[str, Any]]:
    documents = [
        f"{passage['doc'].get('name', 'Source')}\n{passage['text']}"
        for passage in passages
    ]
    try:
        response = _cohere_client(api_key).rerank(
            model=model,
            query=query,
            documents=documents,
            top_n=len(passages),
        )
    except (cohere.core.api_error.ApiError, httpx2.HTTPError, TimeoutError) as error:
        raise RetrievalProviderError(f"Cohere reranking failed: {error}") from error

    results = getattr(response, "results", None)
    if not isinstance(results, list):
        raise RetrievalProviderError("Cohere returned an invalid reranking response.")
    order = [
        result.index
        for result in results
        if isinstance(result.index, int) and not isinstance(result.index, bool)
    ]
    if len(order) != len(passages) or sorted(order) != list(range(len(passages))):
        raise RetrievalProviderError("Cohere returned an invalid passage ranking.")
    return [passages[index] for index in order]
