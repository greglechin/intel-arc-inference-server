"""Tests for loop_check.py: it runs against a fake b70-serve and a fake llama-swap.

    python3 tools/bench/test_loop_check.py
"""
import base64
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_check import captured  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LOOP = "Let me write the file. OK, writing it now. Actually, I've been deliberating too much. " * 40
PROSE = " ".join(f"word{i}" for i in range(400))


def sse(reasoning, content):
    chunks = [{"choices": [{"delta": {"reasoning_content": reasoning}}]},
              {"choices": [{"delta": {"content": content}, "finish_reason": "length"}]}]
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


class Fake(http.server.BaseHTTPRequestHandler):
    """b70-serve (chat, reconfigure) and llama-swap (activity, captures) on one port"""
    state = {}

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
        caps = self.state["captures"]
        if self.path == "/api/metrics/activity?limit=100":
            rows = [{"capture_id": i, "has_capture": True} for i in caps] + [{"has_capture": False}]
            return self.reply({"data": rows, "page": 1, "limit": 100, "total": len(rows), "total_pages": 1})
        i = self.path.rsplit("/", 1)[1]
        req, resp = caps[i]
        self.reply({"req_body": base64.b64encode(json.dumps(req).encode()).decode(),
                    "resp_body": base64.b64encode(resp.encode()).decode()})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s = self.state
        if self.path == "/v1/control/reconfigure":
            applied = []
            for k, v in body.items():
                s["log"].append(f"{k}={v}")
                applied.append({"setting": k, "from": s[k], "to": v})
                s[k] = v
            return self.reply({"applied": applied, "refused": []})
        s["bodies"].append(body)
        loops = s["spec"] != "off" and "presence_penalty" not in body
        self.reply({"choices": [{"message": {"reasoning_content": LOOP if loops else PROSE, "content": ""},
                                 "finish_reason": "length" if loops else "stop"}],
                    "usage": {"completion_tokens": 4000 if loops else 400}})


class LoopCheck(unittest.TestCase):
    def setUp(self):
        Fake.state = {"spec": "dflash", "prefix-cache-gb": "8", "log": [], "bodies": [], "captures": {
            "a": ({"messages": [{"role": "user", "content": "hi"}]}, sse("", PROSE)),
            "b": ({"messages": [{"role": "user", "content": "write it"},
                                {"role": "assistant", "content": "", "reasoning_content": "I should look first."},
                                {"role": "assistant", "content": "ok"}],
                   "stream": True, "max_completion_tokens": 9, "temperature": 1.0}, sse(LOOP, "")),
            "c": ({"prompt": "not a chat"}, sse(LOOP, LOOP)),
        }}
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def test_picks_the_chat_capture_that_loops_most(self):
        req, (reasoning, content, finish) = captured(self.url, None, 10)
        self.assertEqual(req["messages"][0]["content"], "write it")
        self.assertEqual((reasoning, content, finish), (LOOP, "", "length"))

    def test_arms(self):
        with tempfile.TemporaryDirectory() as d:
            out = subprocess.run([sys.executable, os.path.join(HERE, "loop_check.py"), "--url", self.url,
                                  "--llama-swap", self.url, "--runs", "2", "--max-tokens", "100", "--save", d],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            # every run's answer is kept: a looping one with its reasoning, the spec-off ones with theirs
            self.assertEqual(len(os.listdir(d)), 8)
            with open(os.path.join(d, "as-sent-seed2.json"), encoding="utf-8") as f:
                run = json.load(f)
            self.assertEqual((run["arm"], run["seed"], run["finish"], run["ids"]), ("as-sent", 2, "length", 4000))
            self.assertEqual(run["reasoning"], LOOP)
            with open(os.path.join(d, "spec-off-seed1.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["reasoning"], PROSE)
        self.assertIn('"temperature": 1.0', out.stdout)
        self.assertIn("assistant turns: 2, 1 with their reasoning sent back (20 chars)", out.stdout)
        self.assertIn("looped: as-sent 2 of 2, spec-off 0 of 2, cache-off 2 of 2, presence-1 0 of 2", out.stdout)
        s = Fake.state
        # each switch is put back to what the server had
        self.assertEqual(s["log"], ["spec=off", "spec=dflash", "prefix-cache-gb=0", "prefix-cache-gb=8"])
        self.assertEqual([b["seed"] for b in s["bodies"]], [1, 2] * 4)
        for b in s["bodies"]:
            self.assertNotIn("stream", b)
            self.assertNotIn("max_completion_tokens", b)
            self.assertEqual(b["max_tokens"], 100)
        self.assertEqual([b.get("presence_penalty") for b in s["bodies"]], [None] * 6 + [1.0, 1.0])

    def test_first_seed(self):
        with tempfile.TemporaryDirectory() as d:
            out = subprocess.run([sys.executable, os.path.join(HERE, "loop_check.py"), "--url", self.url,
                                  "--llama-swap", self.url, "--arms", "as-sent", "--runs", "2", "--first-seed", "121",
                                  "--save", d], capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(sorted(os.listdir(d)), ["as-sent-seed121.json", "as-sent-seed122.json"])
        self.assertEqual([b["seed"] for b in Fake.state["bodies"]], [121, 122])


if __name__ == "__main__":
    unittest.main()
