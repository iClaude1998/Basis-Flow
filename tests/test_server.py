"""The vLLM server of the judges: a start that fails or never ends is reported with the end of its log."""
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
START = """import sys
from argparse import Namespace
from metrics import vllm_server
vllm_server.model = lambda repo: "/no/model"
arguments = Namespace(memory_fraction=0.9, logs=sys.argv[1], worker=0, start_timeout=4)
print(vllm_server.start("someone/judge", arguments, [], {}))
"""
ANSWERS = """import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
"""


class Server(unittest.TestCase):
    def start(self, program):
        """Start ``program`` in the place of ``vllm.entrypoints.openai.api_server``.  -> (output, errors, seconds)"""
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder, "vllm", "entrypoints", "openai")
            package.mkdir(parents=True)
            (package / "api_server.py").write_text(program)
            started = time.monotonic()
            found = subprocess.run([sys.executable, "-c", START, folder], capture_output=True, text=True, timeout=60,
                                   env={"PYTHONPATH": f"{folder}:{REPO}", "PATH": "/usr/bin:/bin"}, cwd=folder)
            return found.stdout, found.stderr, time.monotonic() - started

    def test_never_ready(self):
        _, errors, seconds = self.start("import time\nprint('loading weights', flush=True)\ntime.sleep(600)")
        self.assertIn("did not answer within 4 seconds", errors)
        self.assertIn("judge_start_timeout", errors)
        self.assertIn("| loading weights", errors)
        self.assertLess(seconds, 45)                              # and no server is left that keeps the pipe open

    def test_stops_while_loading(self):
        _, errors, _ = self.start("raise SystemExit('CUDA out of memory')")
        self.assertIn("stopped with exit code 1", errors)
        self.assertIn("| CUDA out of memory", errors)

    def test_ready(self):
        output, errors, _ = self.start(ANSWERS)
        self.assertRegex(output, r"http://127\.0\.0\.1:\d+/v1")
        self.assertEqual(errors, "")


if __name__ == "__main__":
    unittest.main()
