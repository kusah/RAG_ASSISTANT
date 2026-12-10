from app.database.database import SessionLocal
from app.models.user import User
from app.models.document import Document
from app.auth.hashing import verify_password


with SessionLocal() as db:

    user = db.query(User).filter(
        User.email == "test@example.com"
    ).first()

    assert user is not None, "User not found"

    print("User exists:", user is not None)

    print(
        "Password stored as plaintext:",
        user.hashed_password == "TestUser@2026"
    )

    print(
        "Bcrypt hash detected:",
        user.hashed_password.startswith(
            ("$2a$", "$2b$", "$2y$")
        )
    )

    print(
        "Correct password verified:",
        verify_password(
            "TestUser@2026",
            user.hashed_password
        )
    )

    print(
        "Incorrect password verified:",
        verify_password(
            "WrongPassword123",
            user.hashed_password
        )
    )