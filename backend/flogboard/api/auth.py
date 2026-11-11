"""Single shared password -> signed, HTTP-only session cookie (7 days by default).

- The password comes from FLOGBOARD_PASSWORD and is compared in constant time.
- The cookie is signed with a random secret kept in data/secret.key (created on first start, mode 0600). The
  signing salt includes a hash of the password, so changing the password logs everybody out.
- Failed logins are rate limited per client address.
- Everything under /api requires the cookie, except /api/login and /api/health. Static frontend files are public
  (they contain no data); the frontend shows the login screen on 401.
"""

import hashlib
import hmac
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from pydantic import BaseModel
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from flogboard.config import Settings

COOKIE = "flogboard_session"
PUBLIC_API = {"/api/login", "/api/health"}
MAX_FAILURES = 10  # per window and client
FAILURE_WINDOW_S = 600


def load_secret(data_dir: Path) -> bytes:
    path = data_dir / "secret.key"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(secrets.token_bytes(32))
    return path.read_bytes()


class Auth:
    def __init__(self, settings: Settings):
        if not settings.password:
            raise RuntimeError("FLOGBOARD_PASSWORD is not set; refusing to start without a password")
        self.settings = settings
        salt = "session-" + hashlib.sha256(settings.password.encode()).hexdigest()[:16]
        self.serializer = URLSafeTimedSerializer(load_secret(settings.data_dir), salt=salt)
        self.max_age = int(settings.session_days * 86400)
        self._failures: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_password(self, password: str) -> bool:
        return hmac.compare_digest(password.encode(), self.settings.password.encode())

    def issue(self, response: Response) -> None:
        token = self.serializer.dumps({"v": 1})
        response.set_cookie(
            COOKIE,
            token,
            max_age=self.max_age,
            httponly=True,
            samesite="lax",
            secure=self.settings.secure_cookie,
            path="/",
        )

    def valid(self, token: str | None) -> bool:
        if not token:
            return False
        try:
            self.serializer.loads(token, max_age=self.max_age)
            return True
        except (BadSignature, SignatureExpired):
            return False

    def too_many_failures(self, client: str) -> bool:
        with self._lock:
            q = self._failures[client]
            while q and q[0] < time.time() - FAILURE_WINDOW_S:
                q.popleft()
            return len(q) >= MAX_FAILURES

    def record_failure(self, client: str) -> None:
        with self._lock:
            self._failures[client].append(time.time())


class AuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, auth: Auth):
        super().__init__(app)
        self.auth = auth

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path.startswith("/api") and path not in PUBLIC_API and not self.auth.valid(request.cookies.get(COOKIE)):
            return JSONResponse({"detail": "not authenticated"}, status_code=401)
        return await call_next(request)


class LoginRequest(BaseModel):
    password: str


def router(auth: Auth) -> APIRouter:
    r = APIRouter(prefix="/api", tags=["auth"])

    @r.post("/login")
    def login(body: LoginRequest, request: Request, response: Response):
        client = request.client.host if request.client else "unknown"
        if auth.too_many_failures(client):
            raise HTTPException(429, "too many failed logins, try again later")
        if not auth.check_password(body.password):
            auth.record_failure(client)
            raise HTTPException(401, "wrong password")
        auth.issue(response)
        return {"ok": True}

    @r.post("/logout")
    def logout(response: Response):
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    @r.get("/session")
    def session():
        return {"authenticated": True}  # reaching this means the middleware accepted the cookie

    return r
