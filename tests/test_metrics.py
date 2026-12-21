import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psutil

from codex_agy_api.metrics import Resources, Timings


class MetricsTests(unittest.TestCase):
    def test_bounded_nearest_rank(self):
        timing = Timings()
        self.assertIsNone(timing.snapshot()["p95_ms"])
        timing.record(999, 999, False)
        for i in range(1, 513):
            timing.record(5, i, True)
        data = timing.snapshot()
        self.assertEqual(data["samples"], 512)
        self.assertEqual(data["success_p95_ms"], 487)
        self.assertEqual(data["failed_samples"], 0)
        self.assertEqual(data["p95_ms"], 487)
        self.assertEqual(data["mean_ms"], 256.5)
        self.assertEqual(data["wait_ms"], 5)

    @patch("codex_agy_api.metrics.psutil.Process")
    def test_process_disappearance_and_peak(self, process):
        me = process.return_value
        me.memory_info.return_value.rss = 100
        child = Mock()
        child.name.return_value = "agy"
        child.memory_info.return_value = SimpleNamespace(rss=30)
        gone = Mock()
        gone.name.side_effect = psutil.NoSuchProcess(100)
        me.children.side_effect = [[gone, child], []]
        resources = Resources()
        resources.sample()
        resources.sample()
        snap = resources.snapshot()
        self.assertEqual(snap["rss"], 100)
        self.assertEqual(snap["peaks"]["rss"], 130)
        self.assertEqual(snap["peaks"]["agy"], 30)
        self.assertEqual(snap["children"], 0)
        child.cmdline.assert_not_called()
