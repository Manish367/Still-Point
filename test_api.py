import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.requests import Request

import api
import server as core


class FastAPITests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        database_patch = patch(
            "server.DATABASE",
            Path(self.temp_dir.name) / "test.sqlite3",
        )
        database_patch.start()
        self.addCleanup(database_patch.stop)
        retrieval_index_patch = patch(
            "server.sync_retrieval_index",
            return_value={"indexed": 0, "removed": 0, "failedProviders": []},
        )
        self.retrieval_index_mock = retrieval_index_patch.start()
        self.addCleanup(retrieval_index_patch.stop)
        self.client = TestClient(api.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        registration = self.client.post(
            "/api/auth/register",
            json={"username": "testuser", "password": "test-password-123"},
        )
        self.assertEqual(registration.status_code, 200)
        self.user = core.auth.get_session_user(
            core.DATABASE,
            self.client.cookies.get(api.SESSION_COOKIE),
        )

    def test_state_round_trips_through_sqlite(self):
        response = self.client.get("/api/state")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["documents"], [])

        state = {
            "documents": [{"id": "resume-1", "name": "resume.pdf", "text": "Resume text"}],
            "conversations": [],
            "activeConversationId": None,
            "theme": "dark",
            "favoriteLibrary": False,
            "compact": False,
        }
        response = self.client.put("/api/state", json=state)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        self.assertEqual(self.client.get("/api/state").json(), state)
        self.retrieval_index_mock.assert_called_once_with(
            state["documents"],
            user_id=self.user["id"],
        )

        state["theme"] = "light"
        response = self.client.put("/api/state", json=state)
        self.assertEqual(response.status_code, 200)
        self.retrieval_index_mock.assert_called_once()

    def test_request_rate_limit_returns_retry_after(self):
        with patch("api.client_request_allowed", return_value=False):
            response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["Retry-After"], "60")

    def test_rate_limit_is_bounded_per_client_and_expires(self):
        client_ip = "198.51.100.41"
        now = 1000.0
        for _ in range(api.MAX_CLIENT_REQUESTS_PER_WINDOW):
            self.assertTrue(api.client_request_allowed(client_ip, now))
        self.assertFalse(api.client_request_allowed(client_ip, now))
        self.assertTrue(
            api.client_request_allowed(
                client_ip,
                now + api.CLIENT_REQUEST_WINDOW_SECONDS + 1,
            )
        )

    def test_request_ip_ignores_untrusted_forwarded_for_header(self):
        request = Request({
            "type": "http",
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/",
            "raw_path": b"/",
            "query_string": b"",
            "headers": [(b"x-forwarded-for", b"203.0.113.9")],
            "client": ("192.0.2.12", 1234),
            "server": ("testserver", 80),
        })

        self.assertEqual(api.request_ip(request), "192.0.2.12")

    def test_request_body_limit_applies_without_content_length(self):
        messages = [{
            "type": "http.request",
            "body": b"four",
            "more_body": False,
        }]

        async def receive():
            return messages.pop(0)

        request = Request({
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/chat",
            "raw_path": b"/api/chat",
            "query_string": b"",
            "headers": [],
            "client": ("192.0.2.13", 1234),
            "server": ("testserver", 80),
        }, receive=receive)

        body, error = asyncio.run(
            api.read_limited_body(request, 3, "too large"),
        )

        self.assertIsNone(body)
        self.assertEqual(error.status_code, 413)

    def test_state_updates_are_rate_limited_per_account(self):
        with patch(
            "server.auth.consume_rate_limit",
            return_value=False,
        ) as consume_rate_limit:
            response = self.client.put(
                "/api/state",
                json={
                    "documents": [],
                    "conversations": [],
                    "activeConversationId": None,
                    "theme": "dark",
                    "favoriteLibrary": False,
                    "compact": False,
                },
            )

        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["Retry-After"], "60")
        consume_rate_limit.assert_called_once_with(
            core.DATABASE,
            api.rate_bucket("state-user", self.user["id"]),
            limit=120,
            window_seconds=60,
        )

    def test_static_routes_do_not_expose_environment_files(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/styles.css").status_code, 200)
        self.assertEqual(self.client.get("/app.js").status_code, 200)
        self.assertEqual(self.client.get("/.env").status_code, 404)
        self.assertEqual(self.client.get("/docs").status_code, 404)

    def test_api_routes_require_an_authenticated_account(self):
        guest = TestClient(api.app)
        with guest:
            self.assertEqual(guest.get("/api/state").status_code, 401)
            self.assertEqual(
                guest.post("/api/pdf-text", content=b"%PDF", headers={
                    "Content-Type": "application/pdf",
                }).status_code,
                401,
            )
            self.assertEqual(
                guest.post("/api/chat", json={"question": "hello"}).status_code,
                401,
            )

    def test_user_state_is_isolated_between_accounts(self):
        first_state = {
            "documents": [{"id": "same-id", "name": "private.txt", "text": "first user"}],
            "conversations": [],
            "activeConversationId": None,
            "theme": "dark",
            "favoriteLibrary": False,
            "compact": False,
        }
        self.assertEqual(self.client.put("/api/state", json=first_state).status_code, 200)

        second_registration = self.client.post(
            "/api/auth/register",
            json={"username": "seconduser", "password": "another-password-123"},
        )
        self.assertEqual(second_registration.status_code, 200)
        self.assertEqual(self.client.get("/api/state").json()["documents"], [])
        second_state = {
            "documents": [{"id": "same-id", "name": "other.txt", "text": "second user"}],
            "conversations": [],
            "activeConversationId": None,
            "theme": "dark",
            "favoriteLibrary": False,
            "compact": False,
        }
        self.assertEqual(self.client.put("/api/state", json=second_state).status_code, 200)

        login = self.client.post(
            "/api/auth/login",
            json={"username": "testuser", "password": "test-password-123"},
        )
        self.assertEqual(login.status_code, 200)
        self.assertEqual(self.client.get("/api/state").json(), first_state)

    def test_cross_origin_state_changes_are_rejected(self):
        response = self.client.put(
            "/api/state",
            json={"documents": [], "conversations": [], "activeConversationId": None},
            headers={"Origin": "https://attacker.example"},
        )

        self.assertEqual(response.status_code, 403)

    def test_registration_validates_passwords_and_username_uniqueness(self):
        short_password = self.client.post(
            "/api/auth/register",
            json={"username": "otheruser", "password": "short"},
        )
        duplicate = self.client.post(
            "/api/auth/register",
            json={"username": "testuser", "password": "test-password-123"},
        )

        self.assertEqual(short_password.status_code, 400)
        self.assertEqual(duplicate.status_code, 409)

    def test_account_library_enforces_document_text_limit(self):
        state = {
            "documents": [{
                "id": "large-source",
                "name": "large.txt",
                "text": "x" * (core.MAX_USER_DOCUMENT_TEXT_BYTES + 1),
            }],
            "conversations": [],
            "activeConversationId": None,
            "theme": "dark",
            "favoriteLibrary": False,
            "compact": False,
        }

        response = self.client.put("/api/state", json=state)

        self.assertEqual(response.status_code, 413)

    def test_logout_revokes_the_current_session(self):
        self.assertEqual(self.client.get("/api/auth/me").status_code, 200)
        self.assertEqual(self.client.post("/api/auth/logout").status_code, 200)
        self.assertEqual(self.client.get("/api/auth/me").status_code, 401)

    def test_chat_quota_blocks_provider_calls_when_exhausted(self):
        with patch("server.answer_with_ai") as answer_with_ai, patch(
            "server.auth.consume_chat_quota",
            return_value=False,
        ):
            response = self.client.post(
                "/api/chat",
                json={"question": "What is in my library?"},
            )

        self.assertEqual(response.status_code, 429)
        answer_with_ai.assert_not_called()

    def test_chat_route_preserves_source_scoping(self):
        state = {
            "documents": [{"id": "resume-1", "name": "resume.pdf", "text": "Resume text"}],
            "conversations": [],
            "activeConversationId": None,
            "theme": "dark",
            "favoriteLibrary": False,
            "compact": False,
        }
        self.client.put("/api/state", json=state)
        answer = {
            "text": "Grounded response [S1].",
            "citations": [{"id": "resume-1", "name": "resume.pdf"}],
            "engine": "Stillpoint assistant",
        }
        with patch("server.answer_with_ai", return_value=answer) as answer_with_ai:
            response = self.client.post(
                "/api/chat",
                json={
                    "question": "Summarize this resume",
                    "conversationId": None,
                    "sourceId": "resume-1",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), answer)
        self.assertEqual(answer_with_ai.call_args.kwargs["source_id"], "resume-1")
        self.assertEqual(
            self.retrieval_index_mock.call_args_list[-1].args,
            (state["documents"],),
        )
        self.assertEqual(
            self.retrieval_index_mock.call_args_list[-1].kwargs,
            {"user_id": self.user["id"]},
        )
        self.assertEqual(answer_with_ai.call_args.kwargs["user_id"], self.user["id"])

    def test_state_rejects_malformed_json_and_invalid_shape(self):
        malformed = self.client.put(
            "/api/state",
            content=b"{",
            headers={"Content-Type": "application/json"},
        )
        invalid = self.client.put("/api/state", json={"documents": "not-a-list"})

        self.assertEqual(malformed.status_code, 400)
        self.assertEqual(invalid.status_code, 400)

    def test_pdf_endpoint_rejects_non_pdf_filename(self):
        response = self.client.post(
            "/api/pdf-text?filename=notes.txt",
            content=b"not a pdf",
            headers={"Content-Type": "application/pdf"},
        )

        self.assertEqual(response.status_code, 400)

    def test_pdf_endpoint_requests_password_without_revealing_it(self):
        with patch(
            "api.core.extract_pdf_text",
            side_effect=core.PDFPasswordRequiredError,
        ) as extract_pdf_text:
            response = self.client.post(
                "/api/pdf-text?filename=private.pdf",
                content=b"%PDF",
                headers={"Content-Type": "application/pdf"},
            )

        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["code"], "pdf_password_required")
        extract_pdf_text.assert_called_once_with(b"%PDF", password=None)

    def test_pdf_endpoint_passes_password_only_in_request_header(self):
        with patch(
            "api.core.extract_pdf_text",
            return_value=("PDF text", 1),
        ) as extract_pdf_text:
            response = self.client.post(
                "/api/pdf-text?filename=private.pdf",
                content=b"%PDF",
                headers={
                    "Content-Type": "application/pdf",
                    "X-PDF-Password": "private-secret",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], "PDF text")
        self.assertNotIn("private-secret", str(response.request.url))
        extract_pdf_text.assert_called_once_with(
            b"%PDF",
            password="private-secret",
        )

    def test_pdf_endpoint_decodes_uri_encoded_unicode_password(self):
        from urllib.parse import quote

        unicode_password = "pässwörd-🔒"
        with patch(
            "api.core.extract_pdf_text",
            return_value=("PDF text", 1),
        ) as extract_pdf_text:
            response = self.client.post(
                "/api/pdf-text?filename=private.pdf",
                content=b"%PDF",
                headers={
                    "Content-Type": "application/pdf",
                    "X-PDF-Password": quote(unicode_password, safe=""),
                    "X-PDF-Password-Encoding": "uri",
                },
            )

        self.assertEqual(response.status_code, 200)
        extract_pdf_text.assert_called_once_with(
            b"%PDF",
            password=unicode_password,
        )

    def test_pdf_endpoint_rejects_invalid_password_encoding(self):
        bad_scheme = self.client.post(
            "/api/pdf-text?filename=private.pdf",
            content=b"%PDF",
            headers={
                "Content-Type": "application/pdf",
                "X-PDF-Password": "abc",
                "X-PDF-Password-Encoding": "base64",
            },
        )
        bad_utf8 = self.client.post(
            "/api/pdf-text?filename=private.pdf",
            content=b"%PDF",
            headers={
                "Content-Type": "application/pdf",
                "X-PDF-Password": "%FF%FE",
                "X-PDF-Password-Encoding": "uri",
            },
        )

        self.assertEqual(bad_scheme.status_code, 400)
        self.assertEqual(bad_utf8.status_code, 400)

    def test_pdf_password_prompts_do_not_consume_import_quota(self):
        with patch(
            "api.core.extract_pdf_text",
            side_effect=core.PDFPasswordRequiredError,
        ):
            for _ in range(21):
                response = self.client.post(
                    "/api/pdf-text?filename=private.pdf",
                    content=b"%PDF",
                    headers={"Content-Type": "application/pdf"},
                )
                self.assertEqual(response.status_code, 401)

        with patch(
            "api.core.extract_pdf_text",
            return_value=("PDF text", 1),
        ):
            response = self.client.post(
                "/api/pdf-text?filename=private.pdf",
                content=b"%PDF",
                headers={
                    "Content-Type": "application/pdf",
                    "X-PDF-Password": "secret",
                },
            )
            self.assertEqual(response.status_code, 200)

        with patch(
            "api.core.extract_pdf_text",
            return_value=("PDF text", 1),
        ):
            for _ in range(19):
                response = self.client.post(
                    "/api/pdf-text?filename=private.pdf",
                    content=b"%PDF",
                    headers={"Content-Type": "application/pdf"},
                )
                self.assertEqual(response.status_code, 200)
            blocked = self.client.post(
                "/api/pdf-text?filename=private.pdf",
                content=b"%PDF",
                headers={"Content-Type": "application/pdf"},
            )
            self.assertEqual(blocked.status_code, 429)


if __name__ == "__main__":
    unittest.main()
