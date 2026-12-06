"""Tests for resid_dump.py: it runs against a fake b70-serve --resid-dump (stdlib only).

    python3 tools/interp/test_resid_dump.py

The fake tokenizer is one id a character; the chat prompt renders to a fixed text ending in "<think>". The fake
/v1/completions writes the files a dump names into the directory the tool is told is the server's.
"""
import glob
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CHAT = "<|im_start|>user\nfix it<|im_end|>\n<|im_start|>assistant\n<think>"


class Fake(http.server.BaseHTTPRequestHandler):
    state = {}

    def log_message(self, format, *args):
        pass

    def reply(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s = self.state
        s["log"].append((self.path, body))
        if self.path == "/tokenize":
            text = CHAT if "messages" in body else body["prompt"]
            return self.reply({"count": len(text), "tokens": [ord(c) for c in text]})
        if self.path == "/detokenize":
            return self.reply({"prompt": "".join(chr(i) for i in body["tokens"])})
        if self.path == "/v1/chat/completions":
            return self.reply({"usage": {"prompt_tokens": len(CHAT) + s.get("chat_off_by", 0)}})
        f = body["resid_dump"]
        n = (len(body["prompt"]) - 1 - f["from"]) // f["stride"] + 1
        files = [f["name"] + e for e in (".resid.npy", ".final.npy", ".json")]
        for x in files:
            with open(os.path.join(s["dir"], x), "w") as fh:
                fh.write("{}")
        self.reply({"usage": {"prompt_tokens": len(body["prompt"])},
                    "resid_dump": {"files": files, "positions": n, "bytes": n * 100}})


def save(d, arm, seed, finish, reasoning, repeated=0.1):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{arm}-seed{seed}.json"), "w") as f:
        json.dump({"arm": arm, "seed": seed, "finish": finish, "ids": len(reasoning), "repeated": repeated,
                   "reasoning": reasoning, "content": ""}, f)


class ResidDump(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.out = os.path.join(t, "dumps")
        os.makedirs(self.out)
        Fake.state = {"log": [], "dir": self.out}
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.body = os.path.join(t, "capture.json")
        with open(self.body, "w") as f:
            json.dump({"messages": [{"role": "user", "content": "fix it"}], "tools": [], "stream": True,
                       "reasoning_effort": "xhigh"}, f)
        self.a, self.b = os.path.join(t, "20261206-202006"), os.path.join(t, "int4-collect")
        save(self.a, "as-sent", 1, "stop", "short and done.")
        save(self.a, "as-sent", 2, "length", "Writing now. Actually, let me reconsider. " * 3)
        save(self.a, "as-sent", 3, "stop", "x" * 40)
        save(self.b, "as-sent", 1, "stop", "another clean one")
        save(self.b, "as-sent", 4, "length", "OK, final. Two calls. " * 4)
        save(self.b, "as-sent", 5, "tool_calls", "Here goes. Actually, let me reconsider. Here goes.", repeated=0.2)

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def run_tool(self, *extra):
        return subprocess.run([sys.executable, os.path.join(HERE, "resid_dump.py"), "--url", self.url, "--body",
                               self.body, "--runs", self.a, "--runs", self.b, "--out", self.out, "--stride", "3",
                               *extra], capture_output=True, text=True)

    def test_dumps_stuck_and_clean(self):
        out = self.run_tool("--clean", "2")
        self.assertEqual(out.returncode, 0, out.stderr + out.stdout)
        dumps = [b for p, b in Fake.state["log"] if p == "/v1/completions"]
        names = [d["resid_dump"]["name"] for d in dumps]
        # every stuck run, every recovered one (finished, repeated share >= 0.15), then the two clean runs lowest by
        # seed (both seed 1)
        self.assertEqual(names, ["20261206-202006__as-sent-seed2", "int4-collect__as-sent-seed4",
                                 "int4-collect__as-sent-seed5", "20261206-202006__as-sent-seed1",
                                 "int4-collect__as-sent-seed1"])
        self.assertEqual([d["resid_dump"]["labels"]["recovered"] for d in dumps], [False, False, True, False, False])
        for d in dumps:
            f = d["resid_dump"]
            self.assertTrue(d["prompt"].startswith(CHAT + "\n"))   # the newline the parser drops after <think>
            start, end = len(CHAT), len(d["prompt"])
            self.assertEqual(d["max_tokens"], 1)
            self.assertTrue(start <= f["from"] < start + 3)
            self.assertEqual((end - 1 - f["from"]) % 3, 0)   # the last reasoning position is kept
            self.assertEqual(f["labels"]["reasoning_start"], start)
            self.assertEqual(f["labels"]["stuck"], f["labels"]["finish"] == "length")
        # the chat call that holds /tokenize to the chat route: not streamed, one id
        chat = [b for p, b in Fake.state["log"] if p == "/v1/chat/completions"]
        self.assertEqual(len(chat), 1)
        self.assertEqual(chat[0]["max_tokens"], 1)
        self.assertNotIn("stream", chat[0])
        with open(os.path.join(self.out, "index.json")) as f:
            index = json.load(f)
        self.assertEqual(len(index["runs"]), 5)
        self.assertEqual(index["chat_prompt_tokens"], len(CHAT))
        self.assertEqual(index["special"]["think_end"], [ord(c) for c in "</think>"])
        # a second run resumes: nothing dumped again
        Fake.state["log"].clear()
        again = self.run_tool("--clean", "2")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertFalse([p for p, _ in Fake.state["log"] if p == "/v1/completions"])
        self.assertEqual(again.stdout.count("already in"), 5)

    def test_stops_when_tokenize_is_not_the_chat_route(self):
        Fake.state["chat_off_by"] = 1
        out = self.run_tool()
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("/tokenize renders", out.stderr)
        self.assertFalse(glob.glob(os.path.join(self.out, "*.npy")))


if __name__ == "__main__":
    unittest.main()
