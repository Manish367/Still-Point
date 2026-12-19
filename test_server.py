import io
import urllib.error
import unittest
from unittest.mock import MagicMock, patch

from pypdf import PdfWriter

import server


def make_text_pdf():
    content = b"BT /F1 14 Tf 72 720 Td (Stillpoint PDF sample text.) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            b"<< /Length " + str(len(content)).encode("ascii") + b" >>\n"
            b"stream\n" + content + b"\nendstream"
        ),
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode("ascii"))
        output.extend(obj)
        output.extend(b"\nendobj\n")

    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(output)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        dense_search_patch = patch("server.rag_index.search_dense", return_value=[])
        gemini_enabled_patch = patch("server.GEMINI_ENABLED", True)
        gemini_key_patch = patch("server.GEMINI_API_KEY", "test-gemini-key")
        groq_key_patch = patch("server.GROQ_API_KEY", "")
        cohere_key_patch = patch("server.COHERE_API_KEY", "")
        dense_search_patch.start()
        gemini_enabled_patch.start()
        gemini_key_patch.start()
        groq_key_patch.start()
        cohere_key_patch.start()
        self.addCleanup(dense_search_patch.stop)
        self.addCleanup(gemini_enabled_patch.stop)
        self.addCleanup(gemini_key_patch.stop)
        self.addCleanup(groq_key_patch.stop)
        self.addCleanup(cohere_key_patch.stop)
        self.documents = [
            {
                "id": "hybrid-notes",
                "name": "hybrid-search.md",
                "text": (
                    "Hybrid retrieval combines semantic embeddings with keyword "
                    "search. It improves recall when exact terms and related "
                    "meanings both matter."
                ),
            },
            {
                "id": "garden-notes",
                "name": "garden.md",
                "text": "Water basil regularly and place it in bright sunlight.",
            },
        ]

    def test_retrieves_relevant_document_passages(self):
        passages = server.retrieve_passages(
            "How does hybrid retrieval improve search?", self.documents
        )

        self.assertTrue(passages)
        self.assertEqual(passages[0]["doc"]["id"], "hybrid-notes")
        self.assertIn("semantic embeddings", passages[0]["text"])

    def test_retrieval_can_be_limited_to_one_selected_source(self):
        passages = server.retrieve_passages(
            "How does hybrid retrieval improve search?",
            self.documents,
            source_id="garden-notes",
        )

        self.assertEqual(passages, [])
        passages = server.retrieve_passages(
            "How should I care for basil?",
            self.documents,
            source_id="garden-notes",
        )
        self.assertTrue(passages)
        self.assertTrue(
            all(passage["doc"]["id"] == "garden-notes" for passage in passages)
        )

    def test_dense_retrieval_can_find_passages_without_lexical_matches(self):
        semantic_passage = {
            "doc": {"id": "hybrid-notes", "name": "hybrid-search.md"},
            "text": self.documents[0]["text"],
            "chunk_index": 0,
        }
        with patch(
            "server.rag_index.search_dense",
            return_value=[semantic_passage],
        ):
            passages = server.retrieve_passages("???", self.documents)

        self.assertEqual(len(passages), 1)
        self.assertEqual(passages[0]["doc"]["id"], "hybrid-notes")

    def test_user_dense_retrieval_is_tenant_scoped_and_hides_internal_ids(self):
        private_passage = {
            "doc": {"id": "user-a:hybrid-notes", "name": "hybrid-search.md"},
            "text": self.documents[0]["text"],
            "chunk_index": 0,
        }
        with patch(
            "server.rag_index.search_dense",
            return_value=[private_passage],
        ) as dense_search:
            passages = server.retrieve_passages(
                "???",
                self.documents,
                user_id="user-a",
            )

        self.assertEqual(len(passages), 1)
        self.assertEqual(passages[0]["doc"]["id"], "hybrid-notes")
        self.assertEqual(dense_search.call_args.kwargs["tenant_id"], "user-a")

    def test_user_index_namespaces_document_ids(self):
        with patch(
            "server.rag_index.sync_document_index",
            return_value={"indexed": 1, "removed": 0, "failedProviders": []},
        ) as sync_index:
            server.sync_retrieval_index(
                self.documents,
                user_id="user-a",
            )

        indexed_documents = sync_index.call_args.args[0]
        self.assertEqual(indexed_documents[0]["id"], "user-a:hybrid-notes")
        self.assertEqual(sync_index.call_args.kwargs["tenant_id"], "user-a")

    def test_disabling_gemini_answers_does_not_disable_gemini_embeddings(self):
        with patch("server.GEMINI_ENABLED", False), patch(
            "server.GEMINI_EMBEDDINGS_ENABLED", True
        ), patch("server.rag_index.search_dense", return_value=[]) as dense_search:
            server.retrieve_passages("???", self.documents)

        self.assertTrue(dense_search.call_args.kwargs["gemini_enabled"])

    def test_dense_results_cannot_escape_the_selected_source_scope(self):
        unrelated_passage = {
            "doc": {"id": "garden-notes", "name": "garden.md"},
            "text": self.documents[1]["text"],
            "chunk_index": 0,
        }
        with patch(
            "server.rag_index.search_dense",
            return_value=[unrelated_passage],
        ):
            passages = server.retrieve_passages(
                "???",
                self.documents,
                source_id="hybrid-notes",
            )

        self.assertEqual(passages, [])

    def test_language_model_reranks_fused_candidates(self):
        documents = [
            {
                "id": "first",
                "name": "first.txt",
                "text": "Hybrid search uses exact keyword matching.",
            },
            {
                "id": "second",
                "name": "second.txt",
                "text": "Hybrid search also finds semantic matches.",
            },
        ]
        original_order = server.retrieve_passages(
            "hybrid search", documents, limit=2
        )
        self.assertEqual(len(original_order), 2)

        with patch(
            "server.generate_ai_answer",
            return_value='{"order":[1,0]}',
        ):
            reranked = server.retrieve_passages(
                "hybrid search", documents, limit=1
            )

        self.assertEqual(len(reranked), 1)
        self.assertEqual(reranked[0]["text"], original_order[1]["text"])

    def test_generates_grounded_answer_with_primary_provider_and_citations(self):
        conversation = {
            "messages": [
                {"role": "user", "text": "Earlier question", "id": "old"},
                {"role": "assistant", "text": "Earlier answer", "id": "answer"},
                {"role": "user", "text": "How does hybrid retrieval work?", "id": "current"},
            ]
        }
        with patch(
            "server.request_gemini",
            return_value={
                "candidates": [{
                    "content": {
                        "parts": [{"text": "It combines both methods [S1]."}],
                    },
                }],
            },
        ) as gemini:
            answer = server.answer_with_ai(
                "How does hybrid retrieval work?", conversation, self.documents
            )

        self.assertEqual(answer["engine"], "Stillpoint assistant")
        self.assertEqual(answer["citations"][0]["id"], "hybrid-notes")
        payload = gemini.call_args.args[0]
        self.assertIn(
            "semantic embeddings",
            payload["contents"][-1]["parts"][0]["text"],
        )
        self.assertNotEqual(
            payload["contents"][-2]["parts"][0]["text"],
            "How does hybrid retrieval work?",
        )

    def test_scoped_answer_sends_only_the_selected_source_to_the_model(self):
        with patch(
            "server.request_gemini",
            return_value={
                "candidates": [{
                    "content": {
                        "parts": [{"text": "Water basil regularly [S1]."}],
                    },
                }],
            },
        ) as gemini:
            answer = server.answer_with_ai(
                "How should I care for basil?",
                {},
                self.documents,
                source_id="garden-notes",
            )

        self.assertEqual(answer["citations"][0]["id"], "garden-notes")
        passage_text = gemini.call_args.args[0]["contents"][-1]["parts"][0]["text"]
        self.assertIn("Water basil", passage_text)
        self.assertNotIn("semantic embeddings", passage_text)

    def test_ai_failure_returns_clear_message_without_unverified_passages(self):
        with patch(
            "server.request_gemini",
            side_effect=server.AIProviderError("The service is temporarily unavailable."),
        ):
            answer = server.answer_with_ai(
                "How should I care for basil?",
                {},
                self.documents,
                source_id="garden-notes",
            )

        self.assertTrue(answer["fallback"])
        self.assertIn("AI service is unavailable", answer["text"])
        self.assertNotIn("Water basil regularly", answer["text"])
        self.assertEqual(answer["citations"], [])

    def test_empty_ai_response_returns_clear_message_without_passages(self):
        with patch("server.request_gemini", return_value={"candidates": []}):
            answer = server.answer_with_ai(
                "How does hybrid retrieval improve search?",
                {},
                self.documents,
            )

        self.assertTrue(answer["fallback"])
        self.assertIn("AI service is unavailable", answer["text"])
        self.assertNotIn("semantic embeddings", answer["text"])
        self.assertEqual(answer["citations"], [])

    def test_answer_without_valid_citations_returns_clear_message(self):
        with patch(
            "server.request_gemini",
            return_value={
                "candidates": [{
                    "content": {
                        "parts": [{"text": "The answer has an invented citation [S9]."}],
                    },
                }],
            },
        ):
            answer = server.answer_with_ai(
                "How does hybrid retrieval improve search?", {}, self.documents
            )

        self.assertTrue(answer["fallback"])
        self.assertIn("couldn't verify a grounded answer", answer["text"])
        self.assertNotIn("semantic embeddings", answer["text"])
        self.assertEqual(answer["citations"], [])

    def test_explicit_no_answer_is_returned_without_a_citation(self):
        with patch(
            "server.retrieve_passages",
            return_value=[{
                "doc": self.documents[0],
                "text": self.documents[0]["text"],
            }],
        ), patch(
            "server.request_gemini",
            return_value={
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": server.NO_ANSWER_RESPONSE,
                        }],
                    },
                }],
            },
        ):
            answer = server.answer_with_ai(
                "What salary did I earn?", {}, self.documents
            )

        self.assertEqual(answer["text"], server.NO_ANSWER_RESPONSE)
        self.assertTrue(answer["noAnswer"])
        self.assertEqual(answer["citations"], [])

    def test_scoped_question_without_support_returns_no_answer(self):
        with patch(
            "server.retrieve_passages",
            return_value=[{
                "doc": self.documents[1],
                "text": self.documents[1]["text"],
            }],
        ) as retrieve, patch(
            "server.request_gemini",
            return_value={
                "candidates": [{
                    "content": {
                        "parts": [{"text": server.NO_ANSWER_RESPONSE}],
                    },
                }],
            },
        ) as gemini:
            answer = server.answer_with_ai(
                "Tell me about ML Studio in this document.",
                {},
                self.documents,
                source_id="garden-notes",
            )

        self.assertTrue(answer["noAnswer"])
        self.assertEqual(answer["citations"], [])
        retrieve.assert_called_once_with(
            "Tell me about ML Studio in this document.",
            self.documents,
            source_id="garden-notes",
        )
        prompt = gemini.call_args.args[0]["contents"][-1]["parts"][0]["text"]
        self.assertIn("garden.md", prompt)
        self.assertNotIn("hybrid-search.md", prompt)

    def test_document_name_question_is_answered_locally_with_selected_scope(self):
        with patch("server.request_gemini") as gemini:
            answer = server.answer_with_ai(
                "There are three documents; return the file name of each resume.",
                {},
                self.documents,
                source_id="garden-notes",
            )

        self.assertIn("garden.md", answer["text"])
        self.assertNotIn("hybrid-search.md", answer["text"])
        self.assertEqual(
            [citation["id"] for citation in answer["citations"]],
            ["garden-notes"],
        )
        gemini.assert_not_called()

    def test_does_not_call_llm_when_no_document_passage_matches(self):
        with patch("server.request_gemini") as gemini:
            answer = server.answer_with_ai(
                "What is the capital of Japan?", {}, self.documents
            )

        self.assertEqual(answer["engine"], "Stillpoint assistant")
        self.assertEqual(answer["citations"], [])
        self.assertTrue(answer["noAnswer"])
        gemini.assert_not_called()

    def test_gemini_request_fails_clearly_without_an_api_key(self):
        with patch("server.GEMINI_API_KEY", ""):
            with self.assertRaisesRegex(server.AIProviderError, "not configured"):
                server.request_gemini({})

    def test_gemini_request_retries_one_temporary_overload(self):
        overloaded = urllib.error.HTTPError(
            server.GEMINI_URL,
            503,
            "Unavailable",
            None,
            io.BytesIO(b'{"error":{"message":"temporarily overloaded"}}'),
        )

        successful = MagicMock()
        successful.__enter__.return_value.read.return_value = b'{"candidates":[]}'

        with patch("server.GEMINI_API_KEY", "test-key"), patch(
            "server.urllib.request.urlopen",
            side_effect=[overloaded, successful],
        ) as urlopen, patch("server.time.sleep") as sleep:
            result = server.request_gemini({})

        self.assertEqual(result, {"candidates": []})
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(server.GEMINI_RETRY_DELAY)

    def test_gemini_request_stops_after_one_overload_retry(self):
        def overloaded_response():
            return urllib.error.HTTPError(
                server.GEMINI_URL,
                503,
                "Unavailable",
                None,
                io.BytesIO(b'{"error":{"message":"temporarily overloaded"}}'),
            )

        with patch("server.GEMINI_API_KEY", "test-key"), patch(
            "server.urllib.request.urlopen",
            side_effect=[overloaded_response(), overloaded_response()],
        ) as urlopen, patch("server.time.sleep") as sleep:
            with self.assertRaisesRegex(server.AIProviderError, "HTTP 503"):
                server.request_gemini({})

        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(server.GEMINI_RETRY_DELAY)

    def test_public_provider_errors_hide_provider_and_model_details(self):
        message = server.public_ai_error(
            server.AIProviderError(
                "Gemini API returned HTTP 503: model gemini-3.8-flash is overloaded"
            )
        )

        self.assertNotIn("Gemini", message)
        self.assertNotIn("gemini-3.8-flash", message)
        self.assertIn("temporarily busy", message)

    def test_public_rate_limit_error_does_not_name_the_provider(self):
        message = server.public_ai_error(
            server.AIProviderError("Gemini's free-tier request limit was reached.")
        )

        self.assertNotIn("Gemini", message)
        self.assertIn("usage limit", message)

    def test_gemini_connection_error_includes_the_network_reason(self):
        with patch("server.GEMINI_API_KEY", "test-key"), patch(
            "server.urllib.request.urlopen",
            side_effect=urllib.error.URLError("DNS lookup failed"),
        ):
            with self.assertRaisesRegex(server.AIProviderError, "DNS lookup failed"):
                server.request_gemini({})

    def test_groq_fallback_answers_when_gemini_fails(self):
        with patch("server.GROQ_API_KEY", "test-groq-key"), patch(
            "server.request_gemini",
            side_effect=server.AIProviderError("Gemini API returned HTTP 503"),
        ), patch(
            "server.request_groq",
            return_value="Hybrid retrieval combines both methods [S1].",
        ) as groq:
            answer = server.answer_with_ai(
                "How does hybrid retrieval improve search?", {}, self.documents
            )

        self.assertIn("combines both methods", answer["text"])
        self.assertEqual(answer["citations"][0]["id"], "hybrid-notes")
        groq.assert_called_once()
        self.assertIn(
            "semantic embeddings",
            groq.call_args.args[1][-1]["parts"][0]["text"],
        )

    def test_groq_can_be_selected_without_calling_gemini(self):
        with patch("server.GEMINI_ENABLED", False), patch(
            "server.GROQ_API_KEY", "test-groq-key"
        ), patch("server.request_gemini") as gemini, patch(
            "server.request_groq",
            return_value="Hybrid retrieval combines both methods [S1].",
        ) as groq:
            answer = server.answer_with_ai(
                "How does hybrid retrieval improve search?", {}, self.documents
            )

        self.assertIn("combines both methods", answer["text"])
        gemini.assert_not_called()
        groq.assert_called_once()

    def test_groq_request_sends_openai_compatible_chat_payload(self):
        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta.content = "Grounded answer [S1]."
        client = MagicMock()
        client.chat.completions.create.return_value = [chunk]
        contents = [{
            "role": "user",
            "parts": [{"text": "Question with retrieved context."}],
        }]
        with patch("server.GROQ_API_KEY", "test-groq-key"), patch(
            "server.Groq",
            return_value=client,
        ) as groq_client:
            answer = server.request_groq("Use only the supplied context.", contents)

        groq_client.assert_called_once_with(
            api_key="test-groq-key",
            timeout=server.GROQ_TIMEOUT,
        )
        payload = client.chat.completions.create.call_args.kwargs
        self.assertEqual(answer, "Grounded answer [S1].")
        self.assertEqual(payload["model"], server.GROQ_MODEL)
        self.assertEqual(
            payload["messages"][0],
            {"role": "system", "content": "Use only the supplied context."},
        )
        self.assertEqual(
            payload["messages"][1]["content"],
            "Question with retrieved context.",
        )
        self.assertTrue(payload["stream"])


class PDFTests(unittest.TestCase):
    def test_extracts_selectable_pdf_text(self):
        text, pages = server.extract_pdf_text(make_text_pdf())

        self.assertEqual(pages, 1)
        self.assertIn("Stillpoint PDF sample text.", text)

    def test_rejects_scanned_or_textless_pdf_after_reading_it(self):
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        pdf = io.BytesIO()
        writer.write(pdf)

        with patch("server._ocr_pdf_pages", return_value=[""]):
            with self.assertRaisesRegex(ValueError, "No readable text"):
                server.extract_pdf_text(pdf.getvalue())

    def test_scanned_pages_are_ocr_processed(self):
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        pdf = io.BytesIO()
        writer.write(pdf)
        pdf_data = pdf.getvalue()

        with patch(
            "pytesseract.image_to_string",
            return_value="Text recovered from a scan.",
        ) as ocr:
            text, pages = server.extract_pdf_text(pdf_data)

        self.assertEqual(pages, 1)
        self.assertEqual(text, "Text recovered from a scan.")
        ocr.assert_called_once()
        self.assertEqual(ocr.call_args.kwargs["lang"], "eng")

    def test_encrypted_pdf_requires_password_and_rejects_wrong_password(self):
        writer = PdfWriter()
        writer.append(io.BytesIO(make_text_pdf()))
        writer.encrypt("pdf-secret")
        pdf = io.BytesIO()
        writer.write(pdf)
        pdf_data = pdf.getvalue()

        with self.assertRaises(server.PDFPasswordRequiredError):
            server.extract_pdf_text(pdf_data)
        with self.assertRaises(server.PDFPasswordError):
            server.extract_pdf_text(pdf_data, password="incorrect")

        text, pages = server.extract_pdf_text(pdf_data, password="pdf-secret")

        self.assertEqual(pages, 1)
        self.assertIn("Stillpoint PDF sample text.", text)

    def test_ocr_page_limit_is_enforced_before_rendering(self):
        writer = PdfWriter()
        for _ in range(server.MAX_OCR_PAGES + 1):
            writer.add_blank_page(width=72, height=72)
        pdf = io.BytesIO()
        writer.write(pdf)

        with patch("server._ocr_pdf_pages") as ocr_pages:
            with self.assertRaisesRegex(ValueError, "limited to"):
                server.extract_pdf_text(pdf.getvalue())

        ocr_pages.assert_not_called()

    def test_ocr_rejects_oversized_page_before_rendering(self):
        class FakePage:
            def get_size(self):
                return 100_000, 100_000

            def render(self, **kwargs):
                raise AssertionError("Oversized pages must not be rendered")

            def close(self):
                pass

        class FakeDocument:
            def get_page(self, page_index):
                return FakePage()

            def close(self):
                pass

        with patch("pypdfium2.PdfDocument", return_value=FakeDocument()):
            with self.assertRaisesRegex(ValueError, "too large to OCR safely"):
                server._ocr_pdf_pages(b"pdf", [0])

    def test_encrypted_scanned_pdf_passes_password_to_pdfium(self):
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        writer.encrypt("pdf-secret")
        pdf = io.BytesIO()
        writer.write(pdf)
        pdf_data = pdf.getvalue()

        class FakeImage:
            def close(self):
                pass

        class FakeBitmap:
            def to_pil(self):
                return FakeImage()

            def close(self):
                pass

        class FakePage:
            def get_size(self):
                return 72, 72

            def render(self, **kwargs):
                return FakeBitmap()

            def close(self):
                pass

        class FakeDocument:
            def get_page(self, page_index):
                return FakePage()

            def close(self):
                pass

        with (
            patch("pypdfium2.PdfDocument", return_value=FakeDocument()) as pdf_doc,
            patch(
                "pytesseract.image_to_string",
                return_value="Encrypted scan text.",
            ),
        ):
            text, pages = server.extract_pdf_text(pdf_data, password="pdf-secret")

        self.assertEqual(pages, 1)
        self.assertEqual(text, "Encrypted scan text.")
        pdf_doc.assert_called_once_with(pdf_data, password="pdf-secret")


if __name__ == "__main__":
    unittest.main()
