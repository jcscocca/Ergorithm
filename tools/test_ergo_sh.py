"""python3 -m unittest test_ergo_sh (from this folder). What ergo.sh starts, with a script that prints its arguments as the server."""

import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path


@unittest.skipUnless(os.name == "posix", "ergo.sh needs a Unix shell")
class ErgoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        shutil.copy(Path(__file__).with_name("ergo.sh"), self.dir)
        for name, text in (("mlx-serve", 'echo "$@" --end'), ("caffeinate", ":")):
            (self.dir / name).write_text(f"#!/bin/sh\n{text}\n")
            (self.dir / name).chmod(0o755)

    def run_sh(self, *args, settings=""):
        (self.dir / "ergo.env").write_text(f"LINK=10.0.1.1:7600\nDEVICE=rdma_en3\nMLX={self.dir}/mlx-serve\n{settings}\n")
        env = {"PATH": f"{self.dir}:{os.environ['PATH']}", "HOME": str(self.dir)}
        return subprocess.run(["sh", str(self.dir / "ergo.sh"), *args], env=env, capture_output=True, text=True, timeout=20)

    def start(self, *args, settings=""):
        """The chunk and the SSD's share that the server is started with."""
        log = self.dir / "run" / "host.log"
        if log.exists():
            log.unlink()
        done = self.run_sh(*args, settings=settings)
        self.assertEqual(done.returncode, 0, done.stderr)
        until = time.time() + 10
        while time.time() < until and not (log.exists() and "--end" in log.read_text()):
            time.sleep(0.02)
        words = log.read_text().split()
        self.assertIn("--end", words)
        disk = words[words.index("--prefix-cache-disk") + 1] if "--prefix-cache-disk" in words else None
        return words[words.index("--prefill-chunk") + 1], disk

    def test_host(self):
        self.assertEqual(self.start("host"), ("4096", None))
        self.assertEqual(self.start("host", settings="CHUNK=1024\nDISK=30GB"), ("1024", "30GB"))

    def test_agents(self):
        self.assertEqual(self.start("host", "agents"), ("2048", "40GB"))
        self.assertEqual(self.start("host", "agents", settings="CHUNK=1024\nDISK=30GB"), ("1024", "30GB"))
        self.assertEqual(self.start("host", "agents", settings="DISK="), ("2048", None))

    def test_two_cables(self):
        for devices in ("rdma_en3+rdma_en4", "rdma_en3,rdma_en4"):
            self.start("host", settings=f"DEVICE={devices}")
            words = (self.dir / "run" / "host.log").read_text().split()
            self.assertEqual(words[words.index("--dist-device") + 1], "rdma_en3+rdma_en4")

    def test_solo(self):
        self.assertEqual(self.start("solo"), ("2048", None))
        self.assertEqual(self.start("solo", "agents"), ("2048", "40GB"))

    def test_refuses_another_word(self):
        done = self.run_sh("host", "agent")
        self.assertEqual(done.returncode, 2)
        self.assertIn("takes only: agents", done.stderr)
        self.assertFalse((self.dir / "run").exists())


if __name__ == "__main__":
    unittest.main()
