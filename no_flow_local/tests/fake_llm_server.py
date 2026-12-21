"""(v8.51) A fake OpenAI-compatible LLM server for tests without GPU: GET /v1/models, POST /v1/chat/completions
answers with the FACT of the message (the line as the template wrote it), so the whole local NO path runs
(client -> no_flow_v2 checks -> pool) with no model.

    python -m no_flow_local.tests.fake_llm_server --port 8011
"""
import json
import re
import threading
from argparse import ArgumentParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"


class Handler(BaseHTTPRequestHandler):
    model = MODEL
    calls = 0

    def log_message(self, *args):
        pass

    def send(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self.send({"data": [{"id": self.model}]})
        else:
            self.send({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        if body.get("model") != self.model:
            return self.send({"error": {"message": f"model {body.get('model')} not served"}}, 404)
        msg = body["messages"][-1]["content"]
        m = re.search(r"^FACT: (.*)$", msg, re.M)
        answer = m.group(1).strip() if m else "OK"
        if body.get("max_tokens", 200) <= 5:
            answer = "OK"
        type(self).calls += 1
        self.send({"choices": [{"message": {"role": "assistant", "content": answer}}]})


def start(port=8011):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--port", type=int, default=8011)
    a = p.parse_args()
    print(f"fake LLM server on http://127.0.0.1:{a.port}/v1 ({MODEL})")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
