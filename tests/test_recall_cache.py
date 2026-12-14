"""Offline tests for the background recall cache.

Run with: ``python -m unittest discover -s tests -v``

The provider is loaded from ``__init__.py`` with a stub ``agent.memory_provider``
so the tests do not need a Hermes checkout. ``mempalace`` is never executed:
``_run_mempalace_search`` is replaced with a local fake.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_plugin():
    """Import the plugin with a minimal ``agent.memory_provider`` stub."""
    agent_pkg = types.ModuleType("agent")
    provider_mod = types.ModuleType("agent.memory_provider")

    class MemoryProvider:  # noqa: D401 - stub base class
        pass

    provider_mod.MemoryProvider = MemoryProvider
    agent_pkg.memory_provider = provider_mod
    sys.modules.setdefault("agent", agent_pkg)
    sys.modules.setdefault("agent.memory_provider", provider_mod)

    spec = importlib.util.spec_from_file_location("mempalace_provider", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wait_for(predicate, timeout=2.0, interval=0.01):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


class RecallCacheTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load_plugin()
        self.provider = self.mod.MemPalaceMemoryProvider()
        self.calls = []

        def fake_search(query, max_results=3):
            self.calls.append((query, threading.current_thread().name))
            return "[1] wing / room\n> recalled content\nSource: x\n"

        self.mod._run_mempalace_search = fake_search

    def tearDown(self):
        self.provider.shutdown()

    def test_prefetch_does_not_run_search_on_caller_thread(self):
        gate = threading.Event()

        def blocking_search(query, max_results=3):
            self.calls.append((query, threading.current_thread().name))
            gate.wait(2.0)
            return "[1] wing / room\n> recalled content\nSource: x\n"

        self.mod._run_mempalace_search = blocking_search
        result = self.provider.prefetch("what did we decide")
        self.assertEqual(result, "")  # the search is still blocked: no recall yet
        self.assertTrue(_wait_for(lambda: bool(self.calls)))
        self.assertNotEqual(self.calls[0][1], threading.current_thread().name)
        self.assertTrue(self.calls[0][1].startswith("mempalace-recall"))
        gate.set()
        self.assertTrue(_wait_for(lambda: self.provider._recall_cache is not None))

    def test_cached_result_is_served_without_a_second_search(self):
        self.provider.prefetch("what did we decide")
        self.assertTrue(_wait_for(lambda: self.provider._recall_cache is not None))

        result = self.provider.prefetch("what did we decide")
        self.assertIn("recalled content", result)
        self.assertIn("<memory-context>", result)
        # The refresh window keeps the second call from re-running the CLI.
        self.assertEqual(len(self.calls), 1)

    def test_too_short_query_is_ignored(self):
        self.assertEqual(self.provider.prefetch("?"), "")
        self.assertEqual(self.calls, [])

    def test_session_reset_drops_the_cache(self):
        self.provider.prefetch("what did we decide")
        self.assertTrue(_wait_for(lambda: self.provider._recall_cache is not None))

        self.provider.on_session_switch("new-session", reset=True)
        self.assertIsNone(self.provider._recall_cache)

    def test_extract_content_keeps_only_quoted_lines(self):
        raw = "header\n  > one\nmeta\n> two\n"
        self.assertEqual(self.mod._extract_content(raw), "> one\n> two")


if __name__ == "__main__":
    unittest.main()
