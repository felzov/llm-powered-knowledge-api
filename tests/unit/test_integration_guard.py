"""Integration tests must fail, not skip, when no test database is configured.

A skipped database suite looks green. CI cannot notice a regression here by itself, because the
Makefile always sets `TEST_DATABASE_URL`; this test runs the integration suite without it.
"""

import os
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).parents[2]


def test_the_integration_suite_fails_without_a_test_database_url() -> None:
    environment = {key: value for key, value in os.environ.items() if key != "TEST_DATABASE_URL"}

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-m",
            "integration",
            "-p",
            "no:cacheprovider",
            "tests/integration",
        ],
        cwd=REPOSITORY_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 1, result.stdout
    assert "TEST_DATABASE_URL is not set" in result.stdout
    # Not "nothing passed": a test that needs no database may pass. What must not happen is a
    # database test being skipped.
    assert "skipped" not in result.stdout
