import pytest


@pytest.fixture(autouse=True)
def no_remote_database(monkeypatch):
    """Tests must never touch a database configured in the caller's shell."""
    monkeypatch.delenv("JOBHUNTER_DATABASE_URL", raising=False)
