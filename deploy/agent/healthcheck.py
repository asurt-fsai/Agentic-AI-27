import os
import socket
import sys
import urllib.request
from urllib.parse import urlparse


def http_ok(url):
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def tcp_ok(host, port):
    try:
        socket.create_connection((host, port), timeout=3).close()
        return True
    except OSError:
        return False


db = urlparse(os.environ["DATABASE_URL"])
checks = {
    "postgres": tcp_ok(db.hostname, db.port or 5432),
    "qdrant": http_ok(os.environ["QDRANT_URL"] + "/healthz"),
    "langfuse": http_ok(os.environ["LANGFUSE_HOST"] + "/api/public/health"),
}
for name, ok in checks.items():
    print(f"{name}: {'ok' if ok else 'DOWN'}")
sys.exit(0 if all(checks.values()) else 1)
