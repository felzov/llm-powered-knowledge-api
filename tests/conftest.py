import logging
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def _restore_the_application_logger() -> Iterator[None]:
    # `create_app_from_settings` sets the level of the `knowledge_api` logger and gives it a
    # handler. Without this, a test that calls it would change what every later test logs.
    logger = logging.getLogger("knowledge_api")
    level, handlers = logger.level, list(logger.handlers)
    yield
    logger.setLevel(level)
    logger.handlers[:] = handlers
