"""Bearer-token authentication (JWT, HS256) with two roles.

* client   - the MFA flow: may submit media and read the decision only;
* operator - security staff: may also read scores and per-branch evidence.

Returning only the decision to clients limits threshold probing: an attacker
who can see P_df could tune a deepfake until it falls just under tau1.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import jwt

ROLES = ("client", "operator")
ISSUER = "deepshield"


@dataclass
class Principal:
    subject: str
    role: str


def issue_token(secret: str, subject: str, role: str, ttl_s: int = 3600) -> str:
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    now = int(time.time())
    return jwt.encode({"sub": subject, "role": role, "iss": ISSUER, "iat": now, "exp": now + ttl_s},
                      secret, algorithm="HS256")


def verify_token(secret: str, token: str) -> Principal:
    claims = jwt.decode(token, secret, algorithms=["HS256"], issuer=ISSUER,
                        options={"require": ["sub", "role", "exp", "iss"]})
    if claims["role"] not in ROLES:
        raise jwt.InvalidTokenError("unknown role")
    return Principal(claims["sub"], claims["role"])
