import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock, patch

import rag_index


class RetrievalIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.database = Path(self.temp_dir.name) / "state.sqlite3"
        self.qdrant_path_patch = patch(
            "rag_index.QDRANT_PATH",
            Path(self.temp_dir.name) / "qdrant",
        )
        self.qdrant_url_patch = patch("rag_index.QDRANT_URL", "")
        self.qdrant_path_patch.start()
        self.qdrant_url_patch.start()
        self.addCleanup(self.qdrant_path_patch.stop)
        self.addCleanup(self.qdrant_url_patch.stop)
        self.addCleanup(rag_index.close_qdrant_client)
        rag_index.close_qdrant_client()

    def test_persists_vectors_and_skips_unchanged_document_reindexing(self):
        document = {
            "id": "notes-1",
            "name": "notes.txt",
            "text": "alpha retrieval content",
            "chunks": ["alpha retrieval content"],
        }

        with patch(
            "rag_index._embed_cohere",
            return_value=[[1.0] + [0.0] * (rag_index.COHERE_EMBEDDING_DIMENSIONS - 1)],
        ) as embed:
            first_sync = rag_index.sync_document_index(
                [document],
                self.database,
                cohere_api_key="test-key",
            )
            second_sync = rag_index.sync_document_index(
                [document],
                self.database,
                cohere_api_key="test-key",
            )

        self.assertEqual(first_sync["indexed"], 1)
        self.assertEqual(second_sync["indexed"], 0)
        self.assertEqual(embed.call_count, 1)
        self.assertTrue(
            rag_index.has_indexed_provider(
                self.database,
                "cohere",
                rag_index.COHERE_EMBED_MODEL,
            )
        )

        with patch(
            "rag_index._embed_cohere",
            return_value=[[1.0] + [0.0] * (rag_index.COHERE_EMBEDDING_DIMENSIONS - 1)],
        ):
            matches = rag_index.search_dense(
                "alpha",
                "notes-1",
                self.database,
                cohere_api_key="test-key",
            )

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["doc"]["id"], "notes-1")
        self.assertEqual(matches[0]["text"], "alpha retrieval content")

    def test_dense_search_is_filtered_to_the_authenticated_tenant(self):
        document = {
            "id": "owner-a:notes-1",
            "name": "notes.txt",
            "text": "alpha tenant private content",
            "chunks": ["alpha tenant private content"],
        }

        with patch(
            "rag_index._embed_cohere",
            return_value=[[1.0] + [0.0] * (rag_index.COHERE_EMBEDDING_DIMENSIONS - 1)],
        ):
            rag_index.sync_document_index(
                [document],
                self.database,
                cohere_api_key="test-key",
                tenant_id="owner-a",
            )
            owner_matches = rag_index.search_dense(
                "alpha",
                None,
                self.database,
                cohere_api_key="test-key",
                tenant_id="owner-a",
            )
            other_owner_matches = rag_index.search_dense(
                "alpha",
                None,
                self.database,
                cohere_api_key="test-key",
                tenant_id="owner-b",
            )

        self.assertEqual(len(owner_matches), 1)
        self.assertEqual(owner_matches[0]["doc"]["id"], "owner-a:notes-1")
        self.assertEqual(other_owner_matches, [])

    def test_removing_one_tenants_document_preserves_other_tenant_index(self):
        first_document = {
            "id": "owner-a:shared-id",
            "name": "a.txt",
            "text": "first tenant content",
            "chunks": ["first tenant content"],
        }
        second_document = {
            "id": "owner-b:shared-id",
            "name": "b.txt",
            "text": "second tenant content",
            "chunks": ["second tenant content"],
        }

        with patch(
            "rag_index._embed_cohere",
            return_value=[[1.0] + [0.0] * (rag_index.COHERE_EMBEDDING_DIMENSIONS - 1)],
        ):
            rag_index.sync_document_index(
                [first_document],
                self.database,
                cohere_api_key="test-key",
                tenant_id="owner-a",
            )
            rag_index.sync_document_index(
                [second_document],
                self.database,
                cohere_api_key="test-key",
                tenant_id="owner-b",
            )
            rag_index.sync_document_index(
                [],
                self.database,
                cohere_api_key="test-key",
                tenant_id="owner-a",
            )
            remaining = rag_index.search_dense(
                "second",
                None,
                self.database,
                cohere_api_key="test-key",
                tenant_id="owner-b",
            )

        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0]["doc"]["id"], "owner-b:shared-id")

    def test_removing_document_deletes_its_persisted_vector(self):
        document = {
            "id": "notes-1",
            "name": "notes.txt",
            "text": "alpha retrieval content",
            "chunks": ["alpha retrieval content"],
        }
        with patch(
            "rag_index._embed_cohere",
            return_value=[[1.0] + [0.0] * (rag_index.COHERE_EMBEDDING_DIMENSIONS - 1)],
        ):
            rag_index.sync_document_index(
                [document],
                self.database,
                cohere_api_key="test-key",
            )
            result = rag_index.sync_document_index([], self.database)

        self.assertEqual(result["removed"], 1)
        self.assertFalse(
            rag_index.has_indexed_provider(
                self.database,
                "cohere",
                rag_index.COHERE_EMBED_MODEL,
            )
        )
        response = rag_index._get_qdrant_client().query_points(
            collection_name=rag_index._collection_name(
                "cohere",
                rag_index.COHERE_EMBED_MODEL,
            ),
            query=[1.0] + [0.0] * (rag_index.COHERE_EMBEDDING_DIMENSIONS - 1),
            limit=2,
        )
        self.assertEqual(response.points, [])

    def test_embedding_model_change_uses_a_separate_collection(self):
        document = {
            "id": "notes-1",
            "name": "notes.txt",
            "text": "alpha retrieval content",
            "chunks": ["alpha retrieval content"],
        }
        original_model = rag_index.COHERE_EMBED_MODEL
        vector = [1.0] + [0.0] * (rag_index.COHERE_EMBEDDING_DIMENSIONS - 1)
        with patch("rag_index._embed_cohere", return_value=[vector]):
            rag_index.sync_document_index(
                [document],
                self.database,
                cohere_api_key="test-key",
            )

        updated_model = "embed-v5.0-fast"
        with patch("rag_index.COHERE_EMBED_MODEL", updated_model), patch(
            "rag_index._embed_cohere",
            return_value=[vector],
        ):
            result = rag_index.sync_document_index(
                [document],
                self.database,
                cohere_api_key="test-key",
            )
            updated_collection = rag_index._collection_name(
                "cohere",
                updated_model,
            )
            previous_collection = rag_index._collection_name(
                "cohere",
                original_model,
            )
            self.assertTrue(
                rag_index.has_indexed_provider(
                    self.database,
                    "cohere",
                    updated_model,
                )
            )
            self.assertFalse(
                rag_index.has_indexed_provider(
                    self.database,
                    "cohere",
                    original_model,
                )
            )
            current_points = rag_index._get_qdrant_client().query_points(
                collection_name=updated_collection,
                query=vector,
                limit=2,
            ).points
            previous_points = rag_index._get_qdrant_client().query_points(
                collection_name=previous_collection,
                query=vector,
                limit=2,
            ).points

        self.assertEqual(result["indexed"], 1)
        self.assertEqual(len(current_points), 1)
        self.assertEqual(previous_points, [])

    def test_missing_qdrant_collection_reindexes_matching_manifest_entries(self):
        document = {
            "id": "notes-1",
            "name": "notes.txt",
            "text": "alpha retrieval content",
            "chunks": ["alpha retrieval content"],
        }
        content_hash = rag_index._document_hash(
            document["name"],
            document["text"],
        )
        rag_index.initialize_index_state(self.database)
        with closing(sqlite3.connect(self.database)) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO rag_known_documents (doc_id, content_hash)
                    VALUES (?, ?)
                    """,
                    ("notes-1", content_hash),
                )
                connection.execute(
                    """
                    INSERT INTO rag_index_documents
                        (doc_id, provider, model, content_hash, chunk_count)
                    VALUES (?, 'cohere', ?, ?, 1)
                    """,
                    (
                        "notes-1",
                        rag_index.COHERE_EMBED_MODEL,
                        content_hash,
                    ),
                )
        client = MagicMock()
        client.collection_exists.return_value = False

        with patch("rag_index._get_qdrant_client", return_value=client), patch(
            "rag_index._delete_document_vectors"
        ), patch("rag_index._index_document") as index_document:
            result = rag_index.sync_document_index(
                [document],
                self.database,
                cohere_api_key="test-key",
            )

        self.assertEqual(result["indexed"], 1)
        index_document.assert_called_once()

    def test_dense_search_uses_gemini_when_cohere_embedding_fails(self):
        rag_index.initialize_index_state(self.database)
        with closing(sqlite3.connect(self.database)) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO rag_known_documents (doc_id, content_hash)
                    VALUES ('notes-1', 'current-hash')
                    """
                )
                connection.executemany(
                    """
                    INSERT INTO rag_index_documents
                        (doc_id, provider, model, content_hash, chunk_count)
                    VALUES ('notes-1', ?, ?, 'current-hash', 1)
                    """,
                    [
                        ("cohere", rag_index.COHERE_EMBED_MODEL),
                        ("gemini", rag_index.GEMINI_EMBEDDING_MODEL),
                    ],
                )

        with patch(
            "rag_index._search_provider",
            side_effect=[
                rag_index.RetrievalProviderError("Cohere unavailable"),
                [{
                    "doc": {"id": "notes-1", "name": "notes.txt"},
                    "text": "alpha retrieval content",
                    "chunk_index": 0,
                }],
            ],
        ) as search:
            results = rag_index.search_dense(
                "alpha",
                None,
                self.database,
                cohere_api_key="test-cohere-key",
                gemini_api_key="test-gemini-key",
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(search.call_count, 2)

    def test_gemini_embedding_uses_retrieval_task_and_configured_dimensions(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            "embeddings": [{"values": [0.1] * rag_index.GEMINI_EMBEDDING_DIMENSIONS}],
        }).encode("utf-8")
        with patch("rag_index.urllib.request.urlopen", return_value=response) as urlopen:
            vectors = rag_index._embed_gemini(
                ["sample passage"],
                "test-key",
                "RETRIEVAL_DOCUMENT",
            )

        self.assertEqual(len(vectors), 1)
        self.assertEqual(len(vectors[0]), rag_index.GEMINI_EMBEDDING_DIMENSIONS)
        request = urlopen.call_args.args[0]
        self.assertEqual(
            request.full_url,
            f"{rag_index.GEMINI_EMBEDDING_URL}/{rag_index.GEMINI_EMBEDDING_MODEL}:batchEmbedContents",
        )
        payload = json.loads(request.data)
        self.assertEqual(payload["requests"][0]["taskType"], "RETRIEVAL_DOCUMENT")
        self.assertEqual(
            payload["requests"][0]["outputDimensionality"],
            rag_index.GEMINI_EMBEDDING_DIMENSIONS,
        )

    def test_cohere_reranking_returns_provider_order(self):
        response = MagicMock()
        response.results = [
            MagicMock(index=1),
            MagicMock(index=0),
        ]
        with patch("rag_index._cohere_client") as cohere_client:
            cohere_client.return_value.rerank.return_value = response
            ranked = rag_index.rerank_cohere(
                "question",
                [
                    {"doc": {"name": "first"}, "text": "first passage"},
                    {"doc": {"name": "second"}, "text": "second passage"},
                ],
                "test-key",
            )

        self.assertEqual(ranked[0]["doc"]["name"], "second")
        request = cohere_client.return_value.rerank.call_args.kwargs
        self.assertEqual(request["query"], "question")
        self.assertEqual(request["model"], rag_index.COHERE_RERANK_MODEL)


if __name__ == "__main__":
    unittest.main()
