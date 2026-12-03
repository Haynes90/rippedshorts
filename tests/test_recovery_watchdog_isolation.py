"""Exercise the existing watchdog without importing providers or starting threads."""
import ast
import logging
import os
from pathlib import Path
import threading
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]


def functions():
    tree = ast.parse((ROOT / "telegram_intake.py").read_text(encoding="utf-8"))
    names = {"configure_ripped_telegram_webhook", "_ripped_webhook_watchdog"}
    module = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
    env = {"os": os, "logger": Mock(), "_RIPPED_WEBHOOK_WATCHDOG_STARTED": False,
           "_RIPPED_WEBHOOK_WATCHDOG_LOCK": threading.Lock(),
           "_ensure_ripped_telegram_webhook": Mock(), "_purge_expired_local_artifacts": Mock(),
           "_ensure_storage_headroom": Mock(return_value={"path": "/data", "free_bytes": 1000, "percent_free": 20}),
           "_readiness": Mock(return_value={"ready": True, "checks": {}}),
           "_resume_stale_jobs": Mock(), "_queue_source_intelligence_sync": Mock(), "json": __import__("json")}
    exec(compile(module, str(ROOT / "telegram_intake.py"), "exec"), env)
    return env


class StopIterationLoop(BaseException):
    pass


class RecoveryWatchdogIsolationTests(unittest.TestCase):
    def test_startup_telegram_failure_still_starts_exactly_one_existing_watchdog(self):
        env = functions()
        thread = Mock()
        factory = Mock(return_value=thread)
        env["threading"] = Mock(Thread=factory)
        env["_ensure_ripped_telegram_webhook"].side_effect = ConnectionError("unavailable")
        env["configure_ripped_telegram_webhook"]()
        env["configure_ripped_telegram_webhook"]()
        self.assertTrue(env["_RIPPED_WEBHOOK_WATCHDOG_STARTED"])
        factory.assert_called_once()
        thread.start.assert_called_once()
        self.assertEqual(factory.call_args.kwargs["target"], env["_ripped_webhook_watchdog"])
        env["_resume_stale_jobs"].assert_not_called()  # No unbounded startup replay.

    def run_cycle(self, failing):
        env = functions()
        event = Mock()
        event.wait.side_effect = [None, StopIterationLoop()]
        env["threading"] = Mock(Event=Mock(return_value=event))
        for name in ("_ensure_ripped_telegram_webhook", "_purge_expired_local_artifacts", "_resume_stale_jobs", "_queue_source_intelligence_sync"):
            env[name].__name__ = name
        env[failing].side_effect = ConnectionError("unavailable")
        with self.assertRaises(StopIterationLoop):
            env["_ripped_webhook_watchdog"]()
        return env

    def test_telegram_outage_cannot_skip_existing_bounded_job_recovery(self):
        env = self.run_cycle("_ensure_ripped_telegram_webhook")
        env["_purge_expired_local_artifacts"].assert_called_once()
        env["_resume_stale_jobs"].assert_called_once()
        env["_queue_source_intelligence_sync"].assert_called_once()

    def test_storage_failure_is_still_subject_to_recovery_own_storage_guard(self):
        env = self.run_cycle("_purge_expired_local_artifacts")
        env["_resume_stale_jobs"].assert_called_once()
        env["_queue_source_intelligence_sync"].assert_called_once()

    def test_recovery_error_does_not_prevent_other_independent_maintenance(self):
        env = self.run_cycle("_resume_stale_jobs")
        env["_queue_source_intelligence_sync"].assert_called_once()
        env["logger"].exception.assert_called_once()
