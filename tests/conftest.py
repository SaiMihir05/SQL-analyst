import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from seed_db import build  # noqa: E402

from app.db import Database  # noqa: E402


@pytest.fixture(scope="session")
def db(tmp_path_factory) -> Database:
    path = tmp_path_factory.mktemp("data") / "shop.db"
    build(path)
    return Database(f"sqlite:///{path}")
