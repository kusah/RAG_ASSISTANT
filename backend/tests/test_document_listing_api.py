import unittest

from fastapi.testclient import TestClient

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app

from app.database.database import Base, get_db

from app.models.document import Document


class TestDocumentListingAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.engine = create_engine(
            "sqlite://",
            connect_args={
                "check_same_thread": False,
            },
            poolclass=StaticPool,
        )

        cls.addClassCleanup(cls.engine.dispose)

        Base.metadata.create_all(cls.engine)

        cls.Session = sessionmaker(
            bind=cls.engine,
        )

        previous_overrides = (
            app.dependency_overrides.copy()
        )

        def restore_overrides():

            app.dependency_overrides.clear()

            app.dependency_overrides.update(
                previous_overrides
            )

        cls.addClassCleanup(restore_overrides)

        def override_get_db():

            db = cls.Session()

            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = (
            override_get_db
        )

        cls.client = TestClient(app)

        cls.addClassCleanup(cls.client.close)

        cls.headers_a, cls.user_a = cls.create_user(
            "listing_a"
        )

        cls.headers_b, cls.user_b = cls.create_user(
            "listing_b"
        )

        cls.headers_empty, _ = cls.create_user(
            "listing_empty"
        )

        with cls.Session() as db:

            for index in range(1, 5):

                owner = (
                    cls.user_a
                    if index <= 3
                    else cls.user_b
                )

                db.add(
                    Document(
                        filename=f"document_{index}.pdf",
                        filepath=f"private/{index}.pdf",
                        user_id=owner,
                        sha256_hash=f"{index:064x}",
                        file_size=1000,
                        mime_type="application/pdf",
                        page_count=2,
                        chunk_count=4,
                        processing_status="completed",
                    )
                )

            db.commit()

    @classmethod
    def create_user(cls, username):

        email = f"{username}@example.com"

        password = "TestPassword@2026"

        response = cls.client.post(
            "/auth/register",
            json={
                "username": username,
                "email": email,
                "password": password,
            },
        )

        assert response.status_code in (
            200, 201
        ), response.text

        user_id = response.json()["id"]

        login = cls.client.post(
            "/auth/login",
            json={
                "email": email,
                "password": password,
            },
        )

        assert login.status_code == 200, login.text

        headers = {
            "Authorization": (
                "Bearer "
                + login.json()["access_token"]
            )
        }

        return headers, user_id

    def test_unauthenticated_request(self):

        response = self.client.get("/documents")

        self.assertEqual(response.status_code, 401)

    def test_invalid_token(self):

        response = self.client.get(
            "/documents",
            headers={
                "Authorization": "Bearer invalid-token",
            },
        )

        self.assertEqual(response.status_code, 401)

    def test_owner_document_isolation(self):

        response = self.client.get(
            "/documents",
            headers=self.headers_a,
        )

        self.assertEqual(response.status_code, 200)

        names = {
            item["filename"]
            for item in response.json()["items"]
        }

        self.assertEqual(
            names,
            {
                "document_1.pdf",
                "document_2.pdf",
                "document_3.pdf",
            },
        )

    def test_second_user_isolation(self):

        response = self.client.get(
            "/documents",
            headers=self.headers_b,
        )

        self.assertEqual(response.status_code, 200)

        items = response.json()["items"]

        self.assertEqual(len(items), 1)

        self.assertEqual(
            items[0]["filename"],
            "document_4.pdf",
        )

    def test_user_id_parameter_cannot_override_owner(self):

        response = self.client.get(
            "/documents",
            params={"user_id": self.user_b},
            headers=self.headers_a,
        )

        self.assertEqual(response.status_code, 200)

        names = {
            item["filename"]
            for item in response.json()["items"]
        }

        self.assertNotIn("document_4.pdf", names)

        self.assertEqual(len(names), 3)

    def test_pagination(self):

        first = self.client.get(
            "/documents?limit=2&offset=0",
            headers=self.headers_a,
        )

        second = self.client.get(
            "/documents?limit=2&offset=2",
            headers=self.headers_a,
        )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)

        page_one = first.json()
        page_two = second.json()

        self.assertEqual(len(page_one["items"]), 2)
        self.assertTrue(page_one["has_more"])

        self.assertEqual(len(page_two["items"]), 1)
        self.assertFalse(page_two["has_more"])

        ids_one = {
            x["id"] for x in page_one["items"]
        }

        ids_two = {
            x["id"] for x in page_two["items"]
        }

        self.assertFalse(ids_one & ids_two)

    def test_newest_inserted_first(self):

        response = self.client.get(
            "/documents",
            headers=self.headers_a,
        )

        self.assertEqual(response.status_code, 200)

        ids = [
            item["id"]
            for item in response.json()["items"]
        ]

        self.assertEqual(
            ids,
            sorted(ids, reverse=True),
        )

    def test_empty_library(self):

        response = self.client.get(
            "/documents",
            headers=self.headers_empty,
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["items"],
            [],
        )

        self.assertFalse(response.json()["has_more"])

    def test_invalid_pagination(self):

        for query in (
            "limit=0",
            "limit=101",
            "offset=-1",
            "offset=100001",
        ):

            with self.subTest(query=query):

                response = self.client.get(
                    f"/documents?{query}",
                    headers=self.headers_a,
                )

                self.assertEqual(
                    response.status_code,
                    422,
                )

    def test_internal_fields_not_exposed(self):

        response = self.client.get(
            "/documents",
            headers=self.headers_a,
        )

        self.assertEqual(response.status_code, 200)

        for item in response.json()["items"]:

            self.assertNotIn("filepath", item)
            self.assertNotIn("user_id", item)


if __name__ == "__main__":
    unittest.main()