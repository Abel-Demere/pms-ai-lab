"""Mint a short-lived local development token for one of the synthetic landlords.

    python -m pmsai.api.dev_token A            # prints a token valid for 60 minutes
    python -m pmsai.api.dev_token C --minutes 5

It signs with AI_API_JWT_SECRET (HS256), the same way Supabase's legacy secret does, so the API
verifies it exactly like a real BaleBeyt session token. Never use this secret in production.
"""
from __future__ import annotations

import argparse
import time

import jwt

from .. import config

LANDLORDS = {"A": "c28b2aa8-e123-5ca6-8719-fc30f3e69f5f",
             "B": "6fade960-a08f-560d-b1d5-8c0d593b30ff",
             "C": "543661ef-253d-578d-92f1-4d0b8c55420c"}


def mint(landlord_id: str, minutes: int = 60, secret: str | None = None) -> str:
    secret = secret or config.env("AI_API_JWT_SECRET")
    if not secret:
        raise SystemExit("Set AI_API_JWT_SECRET in .env first (see .env.example)")
    now = int(time.time())
    claims = {"sub": landlord_id, "aud": config.env("AI_API_JWT_AUDIENCE", "authenticated"),
              "role": "authenticated", "iat": now, "exp": now + minutes * 60}
    if config.env("AI_API_JWT_ISSUER"):
        claims["iss"] = config.env("AI_API_JWT_ISSUER")
    return jwt.encode(claims, secret, algorithm="HS256")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("landlord", choices=sorted(LANDLORDS), help="synthetic landlord A, B or C")
    parser.add_argument("--minutes", type=int, default=60)
    args = parser.parse_args()
    print(mint(LANDLORDS[args.landlord], args.minutes))


if __name__ == "__main__":
    main()
