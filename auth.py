import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


PASSWORD_ITERATIONS = 600_000
SESSION_TTL_SECONDS = 14 * 24 * 60 * 60
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{3,32}$")
CHAT_REQUESTS_PER_DAY = 10
GLOBAL_CHAT_REQUESTS_PER_DAY = 20
MAX_ACCOUNTS = 25


class AuthError(Exception):
    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


def _connect(database_path: Path):
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=5)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_auth_database(database_path: Path):
    with closing(_connect(database_path)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS auth_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    expires_at INTEGER NOT NULL,
                    created_at INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS auth_sessions_user_id
                ON auth_sessions(user_id)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS user_states (
                    user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS auth_rate_limits (
                    bucket_key TEXT PRIMARY KEY,
                    window_started INTEGER NOT NULL,
                    request_count INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_daily_usage (
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    usage_date TEXT NOT NULL,
                    request_count INTEGER NOT NULL,
                    PRIMARY KEY (user_id, usage_date)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS service_daily_usage (
                    usage_date TEXT PRIMARY KEY,
                    request_count INTEGER NOT NULL
                )
                """
            )


def _password_hash(password):
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_ITERATIONS,
    )
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"


def _verify_password(password, encoded):
    try:
        algorithm, iterations, salt_hex, digest_hex = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def register_user(database_path: Path, username, password):
    if not isinstance(username, str) or not USERNAME_PATTERN.fullmatch(username):
        raise AuthError("Username must be 3-32 letters, numbers, underscores, or hyphens.")
    if not isinstance(password, str) or not 12 <= len(password) <= 128:
        raise AuthError("Password must be between 12 and 128 characters.")

    user_id = str(uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    password_hash = _password_hash(password)
    try:
        with closing(_connect(database_path)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            account_count = connection.execute(
                "SELECT COUNT(*) FROM users"
            ).fetchone()[0]
            if account_count >= MAX_ACCOUNTS:
                connection.rollback()
                raise AuthError(
                    "This service has reached its current sign-up capacity.",
                    503,
                )
            connection.execute(
                """
                INSERT INTO users (id, username, password_hash, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, username, password_hash, created_at),
            )
            connection.commit()
    except sqlite3.IntegrityError as error:
        raise AuthError("That username is already taken.", 409) from error
    return {"id": user_id, "username": username}


def authenticate_user(database_path: Path, username, password):
    if (
        not isinstance(username, str)
        or len(username) > 32
        or not isinstance(password, str)
        or not 1 <= len(password) <= 128
    ):
        return None
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    if row is None:
        _verify_password(password, _DUMMY_PASSWORD_HASH)
        return None
    if not _verify_password(password, row[2]):
        return None
    return {"id": row[0], "username": row[1]}


def create_session(database_path: Path, user_id):
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
    now = int(time.time())
    with closing(_connect(database_path)) as connection:
        with connection:
            connection.execute(
                "DELETE FROM auth_sessions WHERE expires_at <= ?",
                (now,),
            )
            connection.execute(
                """
                INSERT INTO auth_sessions (token_hash, user_id, expires_at, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (token_hash, user_id, now + SESSION_TTL_SECONDS, now),
            )
    return token


def get_session_user(database_path: Path, token):
    if not isinstance(token, str) or len(token) > 256:
        return None
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = int(time.time())
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            """
            SELECT users.id, users.username
            FROM auth_sessions
            JOIN users ON users.id = auth_sessions.user_id
            WHERE auth_sessions.token_hash = ? AND auth_sessions.expires_at > ?
            """,
            (token_hash, now),
        ).fetchone()
    return {"id": row[0], "username": row[1]} if row else None


def revoke_session(database_path: Path, token):
    if not isinstance(token, str) or len(token) > 256:
        return
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with closing(_connect(database_path)) as connection:
        with connection:
            connection.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ?",
                (token_hash,),
            )


def rate_limit_allowed(database_path: Path, key, limit, window_seconds):
    now = int(time.time())
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            """
            SELECT window_started, request_count
            FROM auth_rate_limits WHERE bucket_key = ?
            """,
            (key,),
        ).fetchone()
    if row is None or now - row[0] >= window_seconds:
        return True
    return row[1] < limit


def consume_rate_limit(database_path: Path, key, limit, window_seconds):
    now = int(time.time())
    with closing(_connect(database_path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "DELETE FROM auth_rate_limits WHERE window_started < ?",
            (now - 86_400,),
        )
        row = connection.execute(
            """
            SELECT window_started, request_count
            FROM auth_rate_limits WHERE bucket_key = ?
            """,
            (key,),
        ).fetchone()
        if row is None or now - row[0] >= window_seconds:
            connection.execute(
                """
                INSERT INTO auth_rate_limits (bucket_key, window_started, request_count)
                VALUES (?, ?, 1)
                ON CONFLICT(bucket_key) DO UPDATE SET
                    window_started = excluded.window_started,
                    request_count = 1
                """,
                (key, now),
            )
            allowed = True
        elif row[1] >= limit:
            allowed = False
        else:
            connection.execute(
                """
                UPDATE auth_rate_limits
                SET request_count = request_count + 1
                WHERE bucket_key = ?
                """,
                (key,),
            )
            allowed = True
        connection.commit()
    return allowed


def consume_chat_quota(database_path: Path, user_id):
    usage_date = datetime.now(timezone.utc).date().isoformat()
    with closing(_connect(database_path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        user_row = connection.execute(
            """
            SELECT request_count FROM chat_daily_usage
            WHERE user_id = ? AND usage_date = ?
            """,
            (user_id, usage_date),
        ).fetchone()
        service_row = connection.execute(
            """
            SELECT request_count FROM service_daily_usage
            WHERE usage_date = ?
            """,
            (usage_date,),
        ).fetchone()
        if (user_row and user_row[0] >= CHAT_REQUESTS_PER_DAY) or (
            service_row and service_row[0] >= GLOBAL_CHAT_REQUESTS_PER_DAY
        ):
            connection.rollback()
            return False
        connection.execute(
            """
            INSERT INTO chat_daily_usage (user_id, usage_date, request_count)
            VALUES (?, ?, 1)
            ON CONFLICT(user_id, usage_date) DO UPDATE SET
                request_count = request_count + 1
            """,
            (user_id, usage_date),
        )
        connection.execute(
        """
        INSERT INTO service_daily_usage (usage_date, request_count)
        VALUES (?, 1)
        ON CONFLICT(usage_date) DO UPDATE SET
            request_count = request_count + 1
        """,
        (usage_date,),
        )
        connection.commit()
    return True


def _make_dummy_password_hash():
    salt = bytes.fromhex("00112233445566778899aabbccddeeff")
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        b"not-a-valid-password",
        salt,
        PASSWORD_ITERATIONS,
    )
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"


_DUMMY_PASSWORD_HASH = _make_dummy_password_hash()
