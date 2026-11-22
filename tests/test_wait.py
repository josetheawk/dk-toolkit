import os
import subprocess
import sys
import unittest

from tools.dk.core import waitcmd


class WaitTest(unittest.TestCase):
    def test_waits_for_real_processes_by_pid(self):
        quick = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.2)"])
        try:
            said = []
            self.assertEqual(waitcmd.wait([quick.pid], timeout=20, poll=0.05, say=said.append), [])
            self.assertTrue(said[0].startswith(f"pid {quick.pid}: exited after"), said)   # a zombie counts as exited
        finally:
            quick.wait()
        self.assertFalse(waitcmd.alive(quick.pid))
        self.assertTrue(waitcmd.alive(os.getpid()))

    def test_timeout_reports_what_still_runs_and_stops_nothing(self):
        t = [0.0]
        said = []
        left = waitcmd.wait([11, 12, 11], timeout=3, poll=1, say=said.append, clock=lambda: t[0],
                            sleep=lambda s: t.__setitem__(0, t[0] + s), alive=lambda pid: pid == 12 or t[0] < 2)
        self.assertEqual(left, [12])
        self.assertEqual(said, ["pid 11: exited after 2 s"])
        self.assertEqual(waitcmd.wait([7], say=said.append, alive=lambda pid: False), [])
        self.assertEqual(said[-1], "pid 7: not running")

    def test_only_numbers_and_never_itself(self):
        import argparse
        p = argparse.ArgumentParser()
        waitcmd._configure(p)
        with self.assertRaises(SystemExit):
            p.parse_args(["python"])                       # a name or pattern is refused by the parser
        self.assertEqual(waitcmd.run(None, p.parse_args([str(os.getpid())])), 2)
        self.assertEqual(waitcmd.run(None, p.parse_args(["1"])), 2)


if __name__ == "__main__":
    unittest.main()
