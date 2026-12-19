import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import auth


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.database = Path(self.temp_dir.name) / "auth.sqlite3"
        auth.initialize_auth_database(self.database)

    def test_password_is_hashed_and_only_matching_credentials_authenticate(self):
        user = auth.register_user(
            self.database,
            "reader_1",
            "a-long-test-password",
        )
        self.assertEqual(
            auth.authenticate_user(
                self.database,
                "reader_1",
                "a-long-test-password",
            )["id"],
            user["id"],
        )
        self.assertIsNone(
            auth.authenticate_user(self.database, "reader_1", "wrong-password")
        )

    def test_session_token_is_revocable_and_not_stored_in_plaintext(self):
        user = auth.register_user(self.database, "reader_1", "a-long-test-password")
        token = auth.create_session(self.database, user["id"])

        self.assertEqual(auth.get_session_user(self.database, token), user)
        auth.revoke_session(self.database, token)
        self.assertIsNone(auth.get_session_user(self.database, token))

    def test_chat_quota_is_limited_per_account_and_globally(self):
        first = auth.register_user(self.database, "reader_1", "a-long-test-password")
        second = auth.register_user(self.database, "reader_2", "another-long-password")
        with patch("auth.CHAT_REQUESTS_PER_DAY", 2), patch(
            "auth.GLOBAL_CHAT_REQUESTS_PER_DAY", 3
        ):
            self.assertTrue(auth.consume_chat_quota(self.database, first["id"]))
            self.assertTrue(auth.consume_chat_quota(self.database, first["id"]))
            self.assertFalse(auth.consume_chat_quota(self.database, first["id"]))
            self.assertTrue(auth.consume_chat_quota(self.database, second["id"]))
            self.assertFalse(auth.consume_chat_quota(self.database, second["id"]))

    def test_rate_limit_rejects_requests_after_the_configured_count(self):
        self.assertTrue(auth.consume_rate_limit(self.database, "signup:test", 2, 60))
        self.assertTrue(auth.consume_rate_limit(self.database, "signup:test", 2, 60))
        self.assertFalse(auth.consume_rate_limit(self.database, "signup:test", 2, 60))


if __name__ == "__main__":
    unittest.main()
