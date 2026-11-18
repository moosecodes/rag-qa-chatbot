"""Google sign-in (OpenID Connect authorization-code flow with PKCE) and signed cookies.

Who may sign in is decided by Google: while the OAuth app's publishing status is "Testing",
only the test users listed on its consent screen get past Google's sign-in page.

The ID token comes straight from Google's token endpoint over TLS, in exchange for a
one-time code plus our client secret and PKCE verifier. OpenID Connect Core (3.1.3.7)
allows TLS to stand in for verifying the token's signature in that case; the claims (issuer,
audience, expiry, nonce, verified email) are still checked.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from urllib.parse import urlencode

import httpx

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_ISSUERS = {"https://accounts.google.com", "accounts.google.com"}

SESSION_COOKIE = "rag_session"
STATE_COOKIE = "rag_oauth"
STATE_MAX_AGE = 600  # seconds to finish signing in at Google


class AuthError(Exception):
    """Sign-in failed. The message is safe to log, not meant for end users."""


def _b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


class Signer:
    """Tamper-proof, expiring JSON tokens for cookies (HMAC-SHA256)."""

    def __init__(self, secret: str, purpose: str = "session"):
        self.key = hashlib.sha256(f"rag-chatbot|{purpose}|{secret}".encode()).digest()

    def _sig(self, body: str) -> str:
        return _b64e(hmac.new(self.key, body.encode(), hashlib.sha256).digest())

    def dumps(self, data: dict, max_age: int) -> str:
        payload = {**data, "exp": int(time.time()) + max_age}
        body = _b64e(json.dumps(payload, separators=(",", ":")).encode())
        return f"{body}.{self._sig(body)}"

    def loads(self, token: str | None) -> dict | None:
        if not token or token.count(".") != 1:
            return None
        body, sig = token.split(".")
        if not hmac.compare_digest(sig, self._sig(body)):
            return None
        try:
            data = json.loads(_b64d(body))
        except ValueError:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("exp"), int):
            return None
        return data if data["exp"] > time.time() else None


@dataclass(frozen=True)
class User:
    sub: str  # Google's stable account id ("guest:<random>" for demo guests)
    email: str
    name: str = ""
    demo: bool = False  # a guest in the shared, read-only demo library

    @property
    def id(self) -> str:
        """Opaque id used for folder and collection names (no email on disk)."""
        return hashlib.sha256(f"google|{self.sub}".encode()).hexdigest()[:24]

    def to_session(self) -> dict:
        d = {"sub": self.sub, "email": self.email, "name": self.name}
        return {**d, "demo": True} if self.demo else d

    @classmethod
    def from_session(cls, data: dict | None) -> "User | None":
        if not data or not isinstance(data.get("sub"), str):
            return None
        if data.get("demo") is True:
            return cls(data["sub"], "", "Demo guest", demo=True)
        if not data.get("email"):
            return None
        return cls(data["sub"], str(data["email"]), str(data.get("name", "")))

    @classmethod
    def guest(cls) -> "User":
        return cls(f"guest:{secrets.token_urlsafe(12)}", "", "Demo guest", demo=True)


def new_login() -> dict:
    """Random state, nonce and PKCE verifier for one sign-in attempt."""
    return {"state": secrets.token_urlsafe(24), "nonce": secrets.token_urlsafe(24),
            "verifier": secrets.token_urlsafe(48)}


def authorize_url(client_id: str, redirect_uri: str, login: dict) -> str:
    challenge = _b64e(hashlib.sha256(login["verifier"].encode()).digest())
    return GOOGLE_AUTH_URL + "?" + urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": login["state"],
        "nonce": login["nonce"],
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "prompt": "select_account",
    })


def exchange_code(code: str, client_id: str, client_secret: str, redirect_uri: str,
                  verifier: str, timeout: float = 10.0) -> dict:
    """Trade the one-time code for tokens at Google's token endpoint."""
    try:
        r = httpx.post(GOOGLE_TOKEN_URL, timeout=timeout, data={
            "code": code, "client_id": client_id, "client_secret": client_secret,
            "redirect_uri": redirect_uri, "grant_type": "authorization_code",
            "code_verifier": verifier,
        })
    except httpx.HTTPError as e:
        raise AuthError(f"token endpoint unreachable ({type(e).__name__})") from e
    if r.status_code != 200:
        raise AuthError(f"token exchange failed (HTTP {r.status_code})")
    return r.json()


def user_from_id_token(id_token: str, client_id: str, nonce: str) -> User:
    parts = (id_token or "").split(".")
    if len(parts) != 3:
        raise AuthError("malformed ID token")
    try:
        claims = json.loads(_b64d(parts[1]))
    except ValueError as e:
        raise AuthError("unreadable ID token") from e

    aud = claims.get("aud")
    if claims.get("iss") not in GOOGLE_ISSUERS:
        raise AuthError("wrong issuer")
    if aud != client_id and not (isinstance(aud, list) and client_id in aud):
        raise AuthError("token is for a different client")
    if not isinstance(claims.get("exp"), (int, float)) or claims["exp"] < time.time():
        raise AuthError("token expired")
    if not hmac.compare_digest(str(claims.get("nonce", "")), nonce):
        raise AuthError("nonce mismatch")
    if claims.get("email_verified") not in (True, "true"):
        raise AuthError("email not verified")
    if not claims.get("sub") or not claims.get("email"):
        raise AuthError("token missing sub/email")
    return User(str(claims["sub"]), str(claims["email"]).lower(), str(claims.get("name", "")))
