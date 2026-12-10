from datetime import datetime, timedelta, timezone

from jose import jwt

from app.config import settings
from app.auth.jwt_handler import (
    create_access_token,
    verify_token
)


# Test 1: Valid token
token = create_access_token(
    {"sub": "test@example.com"}
)

payload = verify_token(token)

assert payload is not None
assert payload["sub"] == "test@example.com"

print("PASS: Valid token accepted")


# Test 2: Tampered token
header, payload_part, signature = token.split(".")

replacement = "A" if signature[0] != "A" else "B"

tampered_token = (
    f"{header}.{payload_part}."
    f"{replacement}{signature[1:]}"
)

assert verify_token(tampered_token) is None

print("PASS: Tampered token rejected")


# Test 3: Expired token
expired_token = jwt.encode(
    {
        "sub": "test@example.com",
        "exp": datetime.now(timezone.utc)
        - timedelta(minutes=5)
    },
    settings.SECRET_KEY,
    algorithm=settings.ALGORITHM
)

assert verify_token(expired_token) is None

print("PASS: Expired token rejected")


# Test 4: Missing expiration
no_exp_token = jwt.encode(
    {"sub": "test@example.com"},
    settings.SECRET_KEY,
    algorithm=settings.ALGORITHM
)

assert verify_token(no_exp_token) is None

print("PASS: Token without expiration rejected")


# Test 5: Missing subject
no_sub_token = jwt.encode(
    {
        "exp": datetime.now(timezone.utc)
        + timedelta(minutes=30)
    },
    settings.SECRET_KEY,
    algorithm=settings.ALGORITHM
)

assert verify_token(no_sub_token) is None

print("PASS: Token without subject rejected")


# Test 6: Malformed token
assert verify_token("invalid.token") is None

print("PASS: Malformed token rejected")


print("\nAll 6 JWT security tests passed!")