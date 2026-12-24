
import unittest

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from jose import jwt

from app.auth.hashing import (
    hash_password,
    verify_password,
)

from app.auth.jwt_handler import (
    create_access_token,
    verify_token,
)

from app.config import settings


class TestPasswordSecurity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.password = "SyntheticTestPassword@123"

        cls.hashed_password = hash_password(
            cls.password
        )

    def test_password_not_stored_as_plaintext(self):

        self.assertNotEqual(
            self.password,
            self.hashed_password,
        )

    def test_bcrypt_hash_format(self):

        self.assertTrue(
            self.hashed_password.startswith(
                ("$2a$", "$2b$", "$2y$")
            )
        )

    def test_correct_password_verified(self):

        self.assertTrue(
            verify_password(
                self.password,
                self.hashed_password,
            )
        )

    def test_incorrect_password_rejected(self):

        self.assertFalse(
            verify_password(
                "IncorrectSyntheticPassword",
                self.hashed_password,
            )
        )

    def test_password_hashes_use_random_salts(self):

        second_hash = hash_password(
            self.password
        )

        self.assertNotEqual(
            self.hashed_password,
            second_hash,
        )

        self.assertTrue(
            verify_password(
                self.password,
                second_hash,
            )
        )


class TestJWTSecurity(unittest.TestCase):

    def setUp(self):

        self.secret = (
            "synthetic-unit-test-secret-key"
            "-not-for-production"
        )

        self.subject = "synthetic@example.com"

        self.settings_patch = patch.multiple(
            settings,
            SECRET_KEY=self.secret,
            ALGORITHM="HS256",
            ACCESS_TOKEN_EXPIRE_MINUTES=30,
        )

        self.settings_patch.start()

        self.addCleanup(
            self.settings_patch.stop
        )

    def encode_token(self, payload):

        return jwt.encode(
            payload,
            self.secret,
            algorithm="HS256",
        )

    def test_valid_token_accepted(self):

        token = create_access_token(
            {"sub": self.subject}
        )

        payload = verify_token(token)

        self.assertIsNotNone(payload)

        self.assertEqual(
            payload["sub"],
            self.subject,
        )

    def test_tampered_token_rejected(self):

        token = create_access_token(
            {"sub": self.subject}
        )

        header, payload, signature = token.split(".")

        replacement = (
            "A" if signature[0] != "A" else "B"
        )

        tampered_token = (
            f"{header}.{payload}."
            f"{replacement}{signature[1:]}"
        )

        self.assertIsNone(
            verify_token(tampered_token)
        )

    def test_expired_token_rejected(self):

        token = self.encode_token(
            {
                "sub": self.subject,
                "exp": datetime.now(timezone.utc)
                - timedelta(minutes=5),
            }
        )

        self.assertIsNone(
            verify_token(token)
        )

    def test_missing_expiration_rejected(self):

        token = self.encode_token(
            {"sub": self.subject}
        )

        self.assertIsNone(
            verify_token(token)
        )

    def test_missing_subject_rejected(self):

        token = self.encode_token(
            {
                "exp": datetime.now(timezone.utc)
                + timedelta(minutes=30),
            }
        )

        self.assertIsNone(
            verify_token(token)
        )

    def test_malformed_token_rejected(self):

        self.assertIsNone(
            verify_token("invalid.token")
        )

    def test_wrong_signature_rejected(self):

        token = jwt.encode(
            {
                "sub": self.subject,
                "exp": datetime.now(timezone.utc)
                + timedelta(minutes=30),
            },
            "different-synthetic-secret",
            algorithm="HS256",
        )

        self.assertIsNone(
            verify_token(token)
        )

    def test_token_contains_future_expiration(self):

        token = create_access_token(
            {"sub": self.subject}
        )

        payload = verify_token(token)

        self.assertIsNotNone(payload)

        self.assertGreater(
            payload["exp"],
            datetime.now(timezone.utc).timestamp(),
        )

    def test_input_dictionary_not_modified(self):

        original = {"sub": self.subject}

        expected = original.copy()

        create_access_token(original)

        self.assertEqual(
            original,
            expected,
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
