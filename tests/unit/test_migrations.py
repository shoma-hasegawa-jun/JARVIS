from __future__ import annotations

import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jarvis.storage import migrations
from jarvis.storage.index import StateStore
from jarvis.storage.migrations import LATEST, V1_MEMORY, SchemaTooNew, current_version, migrate


def tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


class MigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-mig-"))
        self.db = self.tmp / "jarvis.db"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fresh_database_reaches_latest(self) -> None:
        store = StateStore(self.db)
        try:
            self.assertEqual(store.applied_migrations, list(range(1, LATEST + 1)))
            names = {r[0] for r in store.query("SELECT name FROM sqlite_master WHERE type='table'")}
            expected = {"memory_documents", "jobs", "job_events", "approvals", "tool_executions",
                        "handoffs", "handoff_events", "agent_reports"}
            self.assertTrue(expected <= names)
        finally:
            store.close()

    def test_legacy_m1_database_is_upgraded_without_data_loss(self) -> None:
        conn = sqlite3.connect(self.db, isolation_level=None)
        conn.executescript(V1_MEMORY)
        conn.execute("INSERT INTO memory_documents VALUES ('d1','03-Knowledge/d1.md','approved','t','" + "a" * 64
                     + "',1,'internal','x','x')")
        conn.close()
        store = StateStore(self.db)
        try:
            self.assertEqual(store.applied_migrations, list(range(2, LATEST + 1)))
            self.assertIsNotNone(store.get("d1"))
        finally:
            store.close()
        again = StateStore(self.db)
        try:
            self.assertEqual(again.applied_migrations, [], "re-opening is a no-op")
        finally:
            again.close()

    def test_newer_schema_refused(self) -> None:
        StateStore(self.db).close()
        conn = sqlite3.connect(self.db, isolation_level=None)
        conn.execute("INSERT INTO schema_version(version, description) VALUES (99, 'future')")
        conn.close()
        with self.assertRaises(SchemaTooNew):
            StateStore(self.db)

    def test_failed_migration_rolls_back_completely(self) -> None:
        StateStore(self.db).close()
        bad = LATEST + 1
        broken = (*migrations.MIGRATIONS, (bad, "broken", "CREATE TABLE half_done (x INT);\nTHIS IS NOT SQL;"))
        conn = sqlite3.connect(self.db, isolation_level=None)
        with mock.patch.object(migrations, "MIGRATIONS", broken), mock.patch.object(migrations, "LATEST", bad), \
                self.assertRaises(sqlite3.Error):
            migrate(conn, target=bad)
        self.assertEqual(current_version(conn), LATEST)
        self.assertNotIn("half_done", tables(conn))
        conn.close()


if __name__ == "__main__":
    unittest.main()
