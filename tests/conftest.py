"""Keep optional cover-provider work isolated from unrelated regression fixtures."""
from unittest.mock import Mock
import pytest


@pytest.fixture(autouse=True)
def isolate_optional_cover_requests(monkeypatch):
    # Dedicated cover tests call the real queue/generator with an isolated Drive.
    # Other API tests must not leave provider threads running after DB teardown.
    monkeypatch.setattr(__import__('vertical_covers'),'queue',Mock())
