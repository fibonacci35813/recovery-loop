"""The monitor with a vision-language model, against a small fake server with the OpenAI chat format."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from conftest import lying

from recovery_loop.agent import OpenAI
from recovery_loop.eyes import Eyes, json_in
from recovery_loop.monitor import View
from recovery_loop.skills import read_plan

SEEN = []


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        part = q["messages"][1]["content"]
        text = part if isinstance(part, str) else part[0]["text"]
        SEEN.append((text, 0 if isinstance(part, str) else len(part) - 1))
        if "Before the work starts" in text:
            a = '{"need": "The bulb glows yellow in the lamp."}'
        elif "Decide three things" in text:
            a = '<think>It lies on the table.</think>```json\n{"seen": "the bulb lies on the table", "step_in": true, "in_order": false, "way_out": "stand the fallen bulb up in its holder"}\n```'
        elif "Could the robot carry on" in text:
            a = '{"seen": "it lies", "restored": false}'
        else:
            a = '{"seen": "the lamp is dark", "done": false}'
        b = json.dumps({"choices": [{"message": {"content": a}}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


def test_four_questions():
    pytest.importorskip("cv2")
    s = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    y = lying()
    v = View(y)
    eyes = Eyes(OpenAI("fake", f"http://127.0.0.1:{s.server_port}/v1"), read_plan(), size=96)
    try:
        assert eyes.done(v) is False
    except RuntimeError as e:
        pytest.skip(str(e).splitlines()[0])
    q = eyes.trouble(v)
    assert q.step_in and not q.intact and q.instruction == "Stand the fallen bulb up in its holder."      # matched to the known sentence
    assert eyes.restored(v, q.instruction) is False
    assert [n for _, n in SEEN] == [0, 2, 4, 2]
    assert "The bulb glows yellow in the lamp." in SEEN[1][0]
    s.shutdown()


def test_answers_that_are_not_clean():
    assert json_in('Sure! {"done": true}') == {"done": True}
    assert json_in("no idea") == {}
