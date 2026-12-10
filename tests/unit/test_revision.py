"""The revision the code expects is the newest migration."""

from alembic.script import ScriptDirectory

from knowledge_api.data.revision import EXPECTED_REVISION
from tests.migration_helpers import alembic_config


def test_the_expected_revision_is_the_alembic_head() -> None:
    # Fails when a migration is added without updating EXPECTED_REVISION: `/ready` would then
    # report a correctly migrated database as not ready.
    head = ScriptDirectory.from_config(alembic_config()).get_current_head()

    assert head == EXPECTED_REVISION
