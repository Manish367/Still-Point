from collections import OrderedDict, deque
import json
import hashlib
import logging
import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import monotonic
from urllib.parse import unquote, urlsplit

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from starlette.requests import ClientDisconnect

import server as core


LOGGER = logging.getLogger("stillpoint")
SESSION_COOKIE = "stillpoint_session"
SESSION_COOKIE_SECURE = os.getenv(
    "SESSION_COOKIE_SECURE",
    "true" if os.getenv("APP_ENV", "").casefold() == "production" else "false",
).strip().casefold() not in {"0", "false", "no", "off"}
CLIENT_REQUEST_WINDOW_SECONDS = 60
MAX_CLIENT_REQUESTS_PER_WINDOW = 120
MAX_TRACKED_CLIENTS = 4096
def _env_positive_int(name, default):
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(1, value)


MAX_CONCURRENT_PDF_REQUESTS = _env_positive_int("MAX_CONCURRENT_PDF_REQUESTS", 2)
_client_request_lock = Lock()
_client_request_windows = OrderedDict()
_last_client_request_cleanup = 0.0
_pdf_request_slots = BoundedSemaphore(MAX_CONCURRENT_PDF_REQUESTS)


@asynccontextmanager
async def lifespan(app):
    app.state.storage = "sqlite"
    core.initialize_database()
    core.log_provider_configuration()
    try:
        yield
    finally:
        core.rag_index.close_qdrant_client()


app = FastAPI(
    title="Stillpoint",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    if not client_request_allowed(request_ip(request)):
        response = JSONResponse(
            status_code=429,
            content={"error": "Too many requests. Please wait before trying again."},
            headers={"Retry-After": str(CLIENT_REQUEST_WINDOW_SECONDS)},
        )
    elif (
        request.url.path == "/api/pdf-text"
        and not _pdf_request_slots.acquire(blocking=False)
    ):
        response = JSONResponse(
            status_code=429,
            content={"error": "PDF processing is busy. Please try again shortly."},
            headers={"Retry-After": "10"},
        )
    else:
        pdf_slot_acquired = request.url.path == "/api/pdf-text"
        try:
            response = await call_next(request)
        finally:
            if pdf_slot_acquired:
                _pdf_request_slots.release()

    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; base-uri 'self'; object-src 'none'; "
        "frame-ancestors 'none'; form-action 'self'; script-src 'self'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data:; connect-src 'self'"
    )
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    if SESSION_COOKIE_SECURE:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


def current_user(request: Request):
    user = core.auth.get_session_user(
        core.DATABASE,
        request.cookies.get(SESSION_COOKIE),
    )
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in to continue.")
    return user


def request_ip(request: Request):
    client = request.client
    return str(client.host)[:64] if client and client.host else "unknown"


def client_request_allowed(client_ip: str, now=None):
    global _last_client_request_cleanup
    current_time = monotonic() if now is None else now
    cutoff = current_time - CLIENT_REQUEST_WINDOW_SECONDS

    with _client_request_lock:
        if current_time - _last_client_request_cleanup >= CLIENT_REQUEST_WINDOW_SECONDS:
            expired = [
                key
                for key, timestamps in _client_request_windows.items()
                if not timestamps or timestamps[-1] <= cutoff
            ]
            for key in expired:
                del _client_request_windows[key]
            _last_client_request_cleanup = current_time

        timestamps = _client_request_windows.get(client_ip)
        if timestamps is None:
            if len(_client_request_windows) >= MAX_TRACKED_CLIENTS:
                return False
            timestamps = deque()
            _client_request_windows[client_ip] = timestamps
        else:
            _client_request_windows.move_to_end(client_ip)

        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()
        if len(timestamps) >= MAX_CLIENT_REQUESTS_PER_WINDOW:
            return False

        timestamps.append(current_time)
        return True


def check_same_origin(request: Request):
    origin = request.headers.get("origin")
    if origin is None:
        return True
    try:
        parsed = urlsplit(origin)
        return (
            parsed.scheme in {"http", "https"}
            and parsed.netloc.casefold()
            == request.headers.get("host", "").casefold()
        )
    except ValueError:
        return False


async def read_limited_body(request: Request, max_bytes: int, too_large_message: str):
    content_length = request.headers.get("content-length")
    expected_length = None
    if content_length is not None:
        try:
            expected_length = int(content_length)
        except ValueError:
            return None, JSONResponse(
                status_code=400,
                content={"error": "Invalid content length"},
            )
        if expected_length < 0:
            return None, JSONResponse(
                status_code=400,
                content={"error": "Invalid content length"},
            )
        if expected_length > max_bytes:
            return None, JSONResponse(
                status_code=413,
                content={"error": too_large_message},
            )

    chunks = []
    actual_length = 0
    try:
        async for chunk in request.stream():
            actual_length += len(chunk)
            if actual_length > max_bytes:
                return None, JSONResponse(
                    status_code=413,
                    content={"error": too_large_message},
                )
            chunks.append(chunk)
    except ClientDisconnect:
        return None, JSONResponse(
            status_code=400,
            content={"error": "Request body was interrupted"},
        )

    if expected_length is not None and actual_length != expected_length:
        return None, JSONResponse(
            status_code=400,
            content={"error": "Request body length did not match Content-Length"},
        )
    return b"".join(chunks), None


async def read_json_object(request: Request, max_bytes: int):
    body, error_response = await read_limited_body(
        request,
        max_bytes,
        "Request is too large",
    )
    if error_response:
        return None, error_response
    if not body:
        return None, JSONResponse(
            status_code=413,
            content={"error": "Request is too large"},
        )
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, JSONResponse(status_code=400, content={"error": "Request must contain valid JSON"})
    if not isinstance(payload, dict):
        return None, JSONResponse(status_code=400, content={"error": "Request must be a JSON object"})
    return payload, None


def set_session_cookie(response, token):
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=core.auth.SESSION_TTL_SECONDS,
        httponly=True,
        secure=SESSION_COOKIE_SECURE,
        samesite="strict",
        path="/",
    )


def rate_bucket(scope, value):
    digest = hashlib.sha256(str(value).casefold().encode("utf-8")).hexdigest()
    return f"{scope}:{digest}"


@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
def index():
    return FileResponse(core.ROOT / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/styles.css", include_in_schema=False)
def styles():
    return FileResponse(core.ROOT / "styles.css", headers={"Cache-Control": "no-cache"})


@app.get("/app.js", include_in_schema=False)
def javascript():
    return FileResponse(core.ROOT / "app.js", headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
def health():
    return {"ok": True, "storage": app.state.storage}


@app.post("/api/auth/register")
async def register(request: Request):
    if not check_same_origin(request):
        return JSONResponse(status_code=403, content={"error": "Cross-origin request rejected."})
    ip = request_ip(request)
    if not core.auth.consume_rate_limit(
        core.DATABASE,
        rate_bucket("signup-ip", ip),
        limit=8,
        window_seconds=3600,
    ):
        return JSONResponse(status_code=429, content={"error": "Too many sign-up attempts. Try again later."})

    data, error_response = await read_json_object(request, 8 * 1024)
    if error_response:
        return error_response
    try:
        user = await run_in_threadpool(
            core.auth.register_user,
            core.DATABASE,
            data.get("username"),
            data.get("password"),
        )
    except core.auth.AuthError as error:
        return JSONResponse(status_code=error.status_code, content={"error": str(error)})

    token = core.auth.create_session(core.DATABASE, user["id"])
    response = JSONResponse(content={"user": {"username": user["username"]}})
    set_session_cookie(response, token)
    return response


@app.post("/api/auth/login")
async def login(request: Request):
    if not check_same_origin(request):
        return JSONResponse(status_code=403, content={"error": "Cross-origin request rejected."})
    data, error_response = await read_json_object(request, 8 * 1024)
    if error_response:
        return error_response
    username = data.get("username")
    if not isinstance(username, str):
        username = ""
    ip = request_ip(request)
    limited = (
        not core.auth.consume_rate_limit(
            core.DATABASE,
            rate_bucket("login-ip", ip),
            limit=30,
            window_seconds=900,
        )
        or not core.auth.consume_rate_limit(
            core.DATABASE,
            rate_bucket("login-user", username),
            limit=10,
            window_seconds=900,
        )
    )
    if limited:
        return JSONResponse(status_code=429, content={"error": "Too many sign-in attempts. Try again later."})
    user = await run_in_threadpool(
        core.auth.authenticate_user,
        core.DATABASE,
        username,
        data.get("password"),
    )
    if user is None:
        return JSONResponse(status_code=401, content={"error": "Username or password is incorrect."})

    token = core.auth.create_session(core.DATABASE, user["id"])
    response = JSONResponse(content={"user": {"username": user["username"]}})
    set_session_cookie(response, token)
    return response


@app.get("/api/auth/me")
def me(request: Request):
    user = current_user(request)
    return {"user": {"username": user["username"]}}


@app.post("/api/auth/logout")
def logout(request: Request):
    if not check_same_origin(request):
        return JSONResponse(status_code=403, content={"error": "Cross-origin request rejected."})
    core.auth.revoke_session(
        core.DATABASE,
        request.cookies.get(SESSION_COOKIE),
    )
    response = JSONResponse(content={"ok": True})
    response.delete_cookie(
        SESSION_COOKIE,
        httponly=True,
        secure=SESSION_COOKIE_SECURE,
        samesite="strict",
        path="/",
    )
    return response


@app.get("/api/state")
def get_state(request: Request):
    user = current_user(request)
    try:
        state = core.load_user_state(user["id"])
    except (sqlite3.Error, json.JSONDecodeError):
        LOGGER.exception("Could not read local state.")
        return JSONResponse(
            status_code=500,
            content={"error": "Could not read local database"},
        )
    return JSONResponse(
        content=state,
        headers={"Cache-Control": "no-store"},
    )


@app.put("/api/state")
async def put_state(request: Request, background_tasks: BackgroundTasks):
    if not check_same_origin(request):
        return JSONResponse(status_code=403, content={"error": "Cross-origin request rejected."})
    user = current_user(request)
    if not core.auth.consume_rate_limit(
        core.DATABASE,
        rate_bucket("state-user", user["id"]),
        limit=120,
        window_seconds=60,
    ):
        return JSONResponse(
            status_code=429,
            content={"error": "Too many library updates. Please wait before trying again."},
            headers={"Retry-After": "60"},
        )

    body, error_response = await read_limited_body(
        request,
        core.MAX_USER_STATE_BYTES,
        "Local state is too large",
    )
    if error_response:
        return error_response
    try:
        state = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JSONResponse(
            status_code=400,
            content={"error": "Request must contain valid JSON"},
        )
    if not core.valid_state(state):
        return JSONResponse(
            status_code=400,
            content={"error": "State payload has an invalid shape"},
        )
    serialized_state = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    document_text_bytes = sum(
        len(doc.get("text", "").encode("utf-8"))
        for doc in state["documents"]
        if isinstance(doc, dict) and isinstance(doc.get("text", ""), str)
    )
    if (
        len(state["documents"]) > core.MAX_USER_DOCUMENTS
        or len(serialized_state.encode("utf-8")) > core.MAX_USER_STATE_BYTES
        or document_text_bytes > core.MAX_USER_DOCUMENT_TEXT_BYTES
    ):
        return JSONResponse(
            status_code=413,
            content={"error": "Your account library exceeds its storage or indexing limits."},
        )

    try:
        previous_state = core.load_user_state(user["id"])
        documents_changed = state["documents"] != previous_state.get("documents", [])
        updated_at = core.save_user_state(user["id"], state)
    except (sqlite3.Error, json.JSONDecodeError):
        LOGGER.exception("Could not save local state.")
        return JSONResponse(
            status_code=500,
            content={"error": "Could not save local database"},
        )
    if documents_changed:
        background_tasks.add_task(core.sync_user_state_index, user["id"])
    return {"ok": True, "updatedAt": updated_at}


@app.post("/api/pdf-text")
async def pdf_text(request: Request, filename: str = "document.pdf"):
    if not check_same_origin(request):
        return JSONResponse(status_code=403, content={"error": "Cross-origin request rejected."})
    user = current_user(request)
    if not core.auth.rate_limit_allowed(
        core.DATABASE,
        rate_bucket("pdf-user", user["id"]),
        limit=20,
        window_seconds=3600,
    ) or not core.auth.consume_rate_limit(
        core.DATABASE,
        rate_bucket("pdf-attempt", user["id"]),
        limit=60,
        window_seconds=3600,
    ):
        return JSONResponse(
            status_code=429,
            content={"error": "Too many PDF imports. Try again later."},
        )
    password = request.headers.get("x-pdf-password")
    password_encoding = request.headers.get("x-pdf-password-encoding", "").strip().casefold()
    if password_encoding not in {"", "uri"}:
        return JSONResponse(
            status_code=400,
            content={"error": "Unsupported PDF password encoding."},
        )
    if password is not None:
        if password_encoding == "uri":
            if len(password) > core.MAX_PDF_PASSWORD_LENGTH * 12:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": (
                            "PDF passwords are limited to "
                            f"{core.MAX_PDF_PASSWORD_LENGTH} characters."
                        )
                    },
                )
            try:
                password = unquote(password, encoding="utf-8", errors="strict")
            except UnicodeDecodeError:
                return JSONResponse(
                    status_code=400,
                    content={"error": "PDF password header is not valid UTF-8."},
                )
        if len(password) > core.MAX_PDF_PASSWORD_LENGTH:
            return JSONResponse(
                status_code=400,
                content={
                    "error": (
                        "PDF passwords are limited to "
                        f"{core.MAX_PDF_PASSWORD_LENGTH} characters."
                    )
                },
            )
    pdf_too_large_message = "PDF must be between 1 byte and 20 MB."
    body, error_response = await read_limited_body(
        request,
        core.MAX_PDF_BYTES,
        pdf_too_large_message,
    )
    if error_response:
        return error_response
    if not body:
        return JSONResponse(
            status_code=413,
            content={"error": pdf_too_large_message},
        )
    filename = Path(filename.replace("\\", "/")).name
    if Path(filename).suffix.casefold() != ".pdf":
        return JSONResponse(
            status_code=400,
            content={"error": "Only PDF files can be processed here."},
        )

    try:
        text, pages = await run_in_threadpool(
            core.extract_pdf_text,
            body,
            password=password,
        )
    except core.PDFPasswordRequiredError:
        return JSONResponse(
            status_code=401,
            content={
                "error": "This PDF needs a password to unlock.",
                "code": "pdf_password_required",
            },
        )
    except core.PDFPasswordError:
        return JSONResponse(
            status_code=422,
            content={
                "error": "That PDF password is incorrect.",
                "code": "pdf_password_incorrect",
            },
        )
    except core.PDFSupportError as error:
        return JSONResponse(status_code=503, content={"error": str(error)})
    except ValueError as error:
        core.auth.consume_rate_limit(
            core.DATABASE,
            rate_bucket("pdf-user", user["id"]),
            limit=20,
            window_seconds=3600,
        )
        return JSONResponse(
            status_code=422,
            content={"error": f"Could not read this PDF: {error}"},
        )
    core.auth.consume_rate_limit(
        core.DATABASE,
        rate_bucket("pdf-user", user["id"]),
        limit=20,
        window_seconds=3600,
    )
    return {"name": filename, "text": text, "pages": pages}


@app.post("/api/chat")
async def chat(request: Request):
    if not check_same_origin(request):
        return JSONResponse(status_code=403, content={"error": "Cross-origin request rejected."})
    user = current_user(request)
    chat_too_large_message = "Question request is too large"
    body, error_response = await read_limited_body(
        request,
        64 * 1024,
        chat_too_large_message,
    )
    if error_response:
        return error_response
    if not body:
        return JSONResponse(
            status_code=413,
            content={"error": chat_too_large_message},
        )
    try:
        request_data = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JSONResponse(
            status_code=400,
            content={"error": "Request must contain valid JSON"},
        )
    if not isinstance(request_data, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "Request must be a JSON object"},
        )

    question = request_data.get("question")
    conversation_id = request_data.get("conversationId")
    source_id = request_data.get("sourceId")
    if not isinstance(question, str) or not question.strip() or len(question) > 8000:
        return JSONResponse(
            status_code=400,
            content={"error": "Question must contain 1 to 8000 characters."},
        )
    if conversation_id is not None and not isinstance(conversation_id, str):
        return JSONResponse(status_code=400, content={"error": "Invalid conversation ID"})
    if source_id is not None and not isinstance(source_id, str):
        return JSONResponse(status_code=400, content={"error": "Invalid source ID"})

    try:
        state = core.load_user_state(user["id"])
    except (sqlite3.Error, json.JSONDecodeError):
        LOGGER.exception("Could not load local library for chat.")
        return JSONResponse(
            status_code=500,
            content={"error": "Could not load your local library"},
        )

    conversations = state.get("conversations", [])
    conversation = next(
        (item for item in conversations if item.get("id") == conversation_id),
        {},
    )
    documents = state.get("documents", [])
    if source_id and not any(
        isinstance(doc, dict)
        and str(doc.get("id") or doc.get("name") or "") == source_id
        for doc in documents
    ):
        return JSONResponse(
            status_code=400,
            content={"error": "Selected source is no longer in your library."},
        )

    if not core.auth.consume_chat_quota(core.DATABASE, user["id"]):
        return JSONResponse(
            status_code=429,
            content={"error": "You've reached today's question limit. Please try again tomorrow."},
        )

    try:
        await run_in_threadpool(
            core.sync_retrieval_index,
            documents,
            user_id=user["id"],
        )
    except (OSError, sqlite3.Error):
        LOGGER.exception("Could not synchronize the document retrieval index.")

    try:
        return await run_in_threadpool(
            core.answer_with_ai,
            question.strip(),
            conversation,
            documents,
            source_id=source_id or None,
            user_id=user["id"],
        )
    except core.AIProviderError as error:
        LOGGER.warning("AI request failed: %s", error)
        return JSONResponse(
            status_code=503,
            content={"error": core.public_ai_error(error)},
        )
