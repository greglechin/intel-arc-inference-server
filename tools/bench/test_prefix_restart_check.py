"""Tests for prefix_restart_check.py and mode_matrix.py --lives: the judging on canned records, and a two-life run
through a fake docker against a fake server whose second life restores from its disk tier.

    python3 tools/bench/test_prefix_restart_check.py
"""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prefix_restart_check import ROOT, judge, load_cases  # noqa: E402
from test_sampling_check import FAKE_DOCKER  # noqa: E402

A = {"content": "x", "reasoning": None, "tool_calls": [], "finish": "stop"}


class Judge(unittest.TestCase):
    def test_cases(self):
        cases = load_cases(ROOT, 3)
        self.assertEqual(len(cases), 3)
        self.assertTrue(all(c["messages"] and c["tools"] for _, c in cases))

    def test_judge(self):
        self.assertEqual(judge({"answer": A, "cached": 100}, {"answer": A, "cached": 900}), "")
        self.assertIn("different answer", judge({"answer": A, "cached": 0}, {"answer": dict(A, content="y"),
                                                                             "cached": 900}))
        self.assertIn("nothing read back", judge({"answer": A, "cached": 100}, {"answer": A, "cached": 100}))
        self.assertIn("no answer from life 1", judge({"error": "HTTP 500"}, {"answer": A, "cached": 9}))
        self.assertIn("no answer from life 1", judge(None, {"answer": A, "cached": 9}))


class TwoLives(unittest.TestCase):
    def run_matrix(self, restores):
        """mode_matrix.py --lives 2 over the fake docker; the fake server's second life reuses the whole prompt when
        `restores`, else only the shared system prompt as in its first"""
        d = tempfile.mkdtemp()
        runs = os.path.join(d, "runs.txt")

        class Handler(http.server.BaseHTTPRequestHandler):
            seen = set()

            def log_message(self, format, *args):
                pass

            def reply(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.reply({"data": [{"id": "fake"}]} if self.path == "/v1/models" else {"status": "ok"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with open(runs, encoding="utf-8") as f:
                    life = len(f.read().splitlines())
                key = (life, json.dumps(body["messages"]))
                first = not any(k[0] == life for k in Handler.seen)
                Handler.seen.add(key)
                cached = 900 if life == 2 and restores else (0 if first else 100)
                self.reply({"choices": [{"message": {"content": "same", "tool_calls": []}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": cached}}})

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        docker = os.path.join(d, "docker")
        with open(docker, "w", encoding="utf-8") as f:
            f.write(FAKE_DOCKER.format(python=sys.executable, runs=runs))
        os.chmod(docker, 0o755)
        here = os.path.dirname(os.path.abspath(__file__))
        out = subprocess.run(
            [sys.executable, os.path.join(here, "mode_matrix.py"), "--image", "b70:pr", "--model", "/m/Q",
             "--only", "mtp-1card-4", "--lives", "2", "--serve-arg=--prefix-cache-disk", "--serve-arg",
             "/kv/{mode}", "--port", str(server.server_address[1]), "--out", os.path.join(d, "out"), "--",
             sys.executable, os.path.join(here, "prefix_restart_check.py"), "--url", "{url}", "--requests",
             "{requests}", "--life", "{life}", "--state", os.path.join(d, "{mode}.json")],
            env=dict(os.environ, PATH=d + os.pathsep + os.environ["PATH"]), capture_output=True, text=True, timeout=60)
        server.shutdown()
        server.server_close()
        self.assertEqual(out.returncode, 0, out.stderr)
        with open(os.path.join(d, "out", "results.md"), encoding="utf-8") as f:
            row = f.read().splitlines()[2]
        with open(runs, encoding="utf-8") as f:
            argv = f.read().splitlines()
        return row, argv

    def test_restored(self):
        row, argv = self.run_matrix(restores=True)
        self.assertEqual(len(argv), 2)   # two lives, the same server
        self.assertEqual(argv[0], argv[1])
        self.assertIn("--prefix-split-last --prefix-cache-disk /kv/mtp-1card-4", argv[0])
        self.assertIn("1: PASS: life 1, 8 of 8", row)
        self.assertIn("2: PASS: life 2, 8 of 8", row)

    def test_not_restored(self):
        row, _ = self.run_matrix(restores=False)
        self.assertIn("2: FAIL: life 2", row)   # no request reused more than in life 1
        self.assertIn("(exit 1)", row)


if __name__ == "__main__":
    unittest.main()
