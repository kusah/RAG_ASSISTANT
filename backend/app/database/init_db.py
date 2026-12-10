from pathlib import Path

from alembic import command
from alembic.config import Config


def init_db():
    backend_dir = Path(__file__).resolve().parents[2]

    config = Config(str(backend_dir / "alembic.ini"))

    config.set_main_option(
        "script_location",
        str(backend_dir / "alembic"),
    )

    command.upgrade(config, "head")

    print("Database migrations applied successfully!")


if __name__ == "__main__":
    init_db()