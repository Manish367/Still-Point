import os
from pathlib import Path


DATA_PATH = Path("/app/data")
APP_UID = 10001
APP_GID = 10001

DATA_PATH.mkdir(parents=True, exist_ok=True)
os.chown(DATA_PATH, APP_UID, APP_GID)
os.setgid(APP_GID)
os.setuid(APP_UID)
os.execvp(
    "uvicorn",
    [
        "uvicorn",
        "api:app",
        "--host",
        "0.0.0.0",
        "--port",
        os.environ.get("PORT", "8765"),
        "--limit-concurrency",
        "16",
        "--backlog",
        "64",
        "--forwarded-allow-ips",
        os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1"),
    ],
)
