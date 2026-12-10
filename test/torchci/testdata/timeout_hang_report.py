"""Fixture for TestRunTestSupervisorsAndTimeouts: test_2_hang spawns a
SIGINT-ignoring child and sleeps until killed by per-test timeout."""

import os
import subprocess
import sys
import time
from pathlib import Path

from torch.testing._internal.common_utils import run_tests, TestCase


_CHILD_SCRIPT = (
    "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(120)"
)


class TestHang(TestCase):
    def test_1_fast(self):
        self.assertEqual(1 + 1, 2)

    def test_2_hang(self):
        p = subprocess.Popen([sys.executable, "-c", _CHILD_SCRIPT])
        if pid_file := os.environ.get("TIMEOUT_CHILD_PID_FILE"):
            Path(pid_file).write_text(str(p.pid))
        time.sleep(120)

    def test_3_after(self):
        self.assertEqual(2 + 2, 4)


if __name__ == "__main__":
    run_tests()
