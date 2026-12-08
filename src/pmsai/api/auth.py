"""Who is calling: a signed JWT whose `sub` claim is the landlord's user id.

BaleBeyt signs users in with Supabase Auth and keys its rows by that user id, so the API accepts
the access token the app already holds. The landlord id comes only from the verified token, never
from the request body, and it is the value row-level security scopes every query to.

The verification method is chosen by environment variables (read on each request):
* AI_API_JWKS_URL: public keys published by the auth server, for asymmetric tokens
  (Supabase: https://<project>.supabase.co/auth/v1/.well-known/jwks.json).
* AI_API_JWT_SECRET: a shared HS256 secret (Supabase's legacy JWT secret, or local development).
With neither set, every protected request gets 503: the API fails closed.
AI_API_JWT_AUDIENCE (default "authenticated", Supabase's value) and AI_API_JWT_ISSUER (optional)
are checked too. Each method accepts only its own algorithms, so an HS256 token can never be
verified with a public key (the classic algorithm-confusion attack), and "none" is never accepted.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .. import config

ASYMMETRIC = ["RS256", "ES256", "EdDSA"]
_bearer = HTTPBearer(auto_error=False)
_jwks_clients: dict[str, jwt.PyJWKClient] = {}


@dataclass(frozen=True)
class Caller:
    landlord_id: str


def auth_method() -> str:
    if config.env("AI_API_JWKS_URL"):
        return "jwks"
    if config.env("AI_API_JWT_SECRET"):
        return "hs256"
    return "not configured"


def _unauthorized(detail: str = "Invalid or expired token") -> HTTPException:
    return HTTPException(401, detail, headers={"WWW-Authenticate": "Bearer"})


def _key(token: str):
    url = config.env("AI_API_JWKS_URL")
    if url:
        client = _jwks_clients.setdefault(url, jwt.PyJWKClient(url, cache_keys=True, lifespan=3600))
        return client.get_signing_key_from_jwt(token).key, ASYMMETRIC
    secret = config.env("AI_API_JWT_SECRET")
    if secret:
        return secret, ["HS256"]
    raise HTTPException(503, "Authentication is not configured on this server")


def verify(token: str) -> Caller:
    try:
        key, algorithms = _key(token)
        claims = jwt.decode(token, key, algorithms=algorithms,
                            audience=config.env("AI_API_JWT_AUDIENCE", "authenticated"),
                            issuer=config.env("AI_API_JWT_ISSUER"),
                            options={"require": ["exp", "sub"]}, leeway=30)
        return Caller(str(uuid.UUID(str(claims["sub"]))))
    except HTTPException:
        raise
    except (jwt.PyJWTError, ValueError, KeyError):
        raise _unauthorized() from None


def caller(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> Caller:
    if credentials is None:
        raise _unauthorized("Missing bearer token")
    return verify(credentials.credentials)
