"""Tests for sampling_check.py and mode_matrix.py: canned responses and `docker inspect` output, and both run against a
fake server and a fake docker.

    python3 tools/bench/test_sampling_check.py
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
from mode_matrix import MODES, like_args, mode_name  # noqa: E402
from sampling_check import ROOT, kinds, load_case, request_body, verdict  # noqa: E402

# docker as mode_matrix.py calls it: `run` records its arguments, a container is always running, `logs` has one line
FAKE_DOCKER = """#!{python}
import json, sys
a = sys.argv[1:]
if a[0] == "run":
    with open("{runs}", "a") as f:
        f.write(" ".join(a) + "\\n")
    print("0123")
elif a[0] == "container":
    print(json.dumps([{{"State": {{"Running": True}}}}]))
elif a[0] == "logs":
    print("b70-serve: fake")
"""


def answer(content="", calls=(), finish="stop"):
    return {"choices": [{"message": {"content": content, "tool_calls": list(calls)}, "finish_reason": finish}],
            "usage": {"completion_tokens": 7}}


CALL = {"type": "function", "function": {"name": "grep", "arguments": "{}"}}


class SamplingCheck(unittest.TestCase):
    def test_case_is_a_conversation_with_tools(self):
        name, case = load_case(ROOT, None)
        self.assertTrue(name)
        self.assertTrue(case["messages"] and case["tools"])

    def test_bodies(self):
        case = {"messages": [], "tools": []}
        plain = request_body("m", case, "plain", 248058, 64, 0)
        self.assertNotIn("logit_bias", plain)
        self.assertEqual(plain["temperature"], 0.0)
        banned = request_body("m", case, "banned", 248058, 64, 0)
        self.assertEqual(banned["logit_bias"], {"248058": -100})
        self.assertEqual(banned["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("reasoning_effort", banned)
        self.assertEqual(banned["temperature"], 0.0)
        sampled = request_body("m", case, "sampled", 248058, 64, 3)
        self.assertEqual((sampled["temperature"], sampled["presence_penalty"], sampled["seed"]), (0.7, 1.5, 3))
        self.assertEqual(sampled["logit_bias"], {"248058": -100})

    def test_kinds(self):
        self.assertEqual(kinds(1), ["plain", "banned", "sampled"])
        self.assertEqual(kinds(4), ["plain", "banned", "sampled", "banned"])

    def test_verdict(self):
        self.assertEqual(verdict("plain", 200, answer(calls=[CALL], finish="tool_calls"), "<tool_call>"), "")
        self.assertIn("no tool call", verdict("plain", 200, answer("text"), "<tool_call>"))
        self.assertEqual(verdict("banned", 200, answer("I would grep for it."), "<tool_call>"), "")
        self.assertEqual(verdict("sampled", 200, answer("cut", finish="length"), "<tool_call>"), "")
        self.assertIn("through the ban", verdict("banned", 200, answer(calls=[CALL], finish="tool_calls"),
                                                 "<tool_call>"))
        self.assertIn("opener", verdict("banned", 200, answer("<tool_call>{}"), "<tool_call>"))
        self.assertIn("empty", verdict("sampled", 200, answer(" "), "<tool_call>"))
        self.assertIn("HTTP 400", verdict("banned", 400, {"error": {"message": "x"}}, "<tool_call>"))


class ModeMatrix(unittest.TestCase):
    def test_runs_against_a_server(self):
        """mode_matrix.py through a docker that records its runs, sampling_check.py against a server that honours
        logit_bias as b70-serve does (a tool call unless the opener is banned)"""
        class Handler(http.server.BaseHTTPRequestHandler):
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
                if self.path == "/tokenize":
                    self.reply({"tokens": [248058]})
                elif "248058" in body.get("logit_bias", {}):
                    self.reply(answer("I would grep for it."))
                else:
                    self.reply(answer(calls=[CALL], finish="tool_calls"))

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            runs = os.path.join(d, "runs.txt")
            docker = os.path.join(d, "docker")
            with open(docker, "w", encoding="utf-8") as f:
                f.write(FAKE_DOCKER.format(python=sys.executable, runs=runs))
            os.chmod(docker, 0o755)
            env = dict(os.environ, PATH=d + os.pathsep + os.environ["PATH"])
            here = os.path.dirname(os.path.abspath(__file__))
            out = subprocess.run(
                [sys.executable, os.path.join(here, "mode_matrix.py"), "--image", "b70:pr", "--model", "/m/Q",
                 "--draft-model", "/m/D", "--only", "mtp-1card-1,dflash-tp-4", "--port",
                 str(server.server_address[1]), "--out", os.path.join(d, "out"), "--",
                 "bash", "-c", f"{sys.executable} {os.path.join(here, 'sampling_check.py')} --url {{url}} --requests "
                 f"{{requests}} | tee {d}/{{mode}}.mine.txt"], env=env, capture_output=True, text=True, timeout=60)
            server.shutdown()
            server.server_close()
            self.assertEqual(out.returncode, 0, out.stderr)
            with open(os.path.join(d, "out", "results.md"), encoding="utf-8") as f:
                rows = f.read().splitlines()[2:]
            self.assertEqual([r.split(" | ")[0] for r in rows], ["| mtp-1card-1", "| dflash-tp-4"])
            self.assertTrue(all("PASS: " in r for r in rows), rows)
            with open(os.path.join(d, "dflash-tp-4.mine.txt"), encoding="utf-8") as f:   # {mode} in the check
                self.assertIn("PASS: 4 of 4", f.read())
            with open(runs, encoding="utf-8") as f:
                argv = f.read().splitlines()
            self.assertIn("b70:pr /m/Q --parallel 1 --max-num-seqs 1 --spec mtp --prefix-split-last", argv[0])
            self.assertTrue(argv[1].endswith("--parallel tp --max-num-seqs 4 --spec dflash --prefix-split-last "
                                             "--draft-model /m/D"), argv[1])
            self.assertIn("--device /dev/dri", argv[0])

    def test_modes(self):
        names = [mode_name(*m) for m in MODES]
        self.assertEqual(len(names), 14)
        self.assertIn("mtp-tp-8", names)
        self.assertIn("dflash-tp-4", names)
        self.assertNotIn("dflash-tp-8", names)
        self.assertIn("dflash-1card-1", names)
        self.assertIn("mtp-replica-8", names)

    def test_like_args(self):
        container = {
            "Mounts": [{"Type": "bind", "Source": "/mnt/ssd/m", "Destination": "/mnt/ssd/m", "RW": False},
                       {"Type": "volume", "Name": "hf", "Destination": "/root/.cache/huggingface", "RW": True}],
            "Config": {"Env": ["PATH=/usr/bin", "ZE_AFFINITY_MASK=0", "HF_HUB_OFFLINE=1"],
                       "Cmd": ["/m/Q", "--spec", "dflash", "--draft-model", "/mnt/ssd/d", "--parallel", "1"]},
            "HostConfig": {"GroupAdd": ["993"], "Ulimits": [{"Name": "memlock", "Soft": -1, "Hard": -1}],
                           "ShmSize": 67108864, "IpcMode": "private", "CapAdd": None}}
        args, draft = like_args(container, {"PATH=/usr/bin"})
        self.assertEqual(draft, "/mnt/ssd/d")
        self.assertEqual(args, ["-v", "/mnt/ssd/m:/mnt/ssd/m:ro", "-v", "hf:/root/.cache/huggingface",
                                "-e", "HF_HUB_OFFLINE=1", "--group-add", "993", "--ulimit", "memlock=-1:-1"])


if __name__ == "__main__":
    unittest.main()
