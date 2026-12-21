"""(v8.51) Local LLM clients with the interface of api/openai_client.OpenAIChat: text(model, system, message,
temperature, max_tokens) -> the answer. No key, nothing leaves the machine.

    vllm  an OpenAI-compatible server on this machine (vLLM; llama.cpp server / Ollama work too):
          http://127.0.0.1:8000/v1/chat/completions
    hf    the model loaded in this process with transformers (no server; slower, for a quick test)

Qwen3-4B-Instruct-2507 has no thinking mode; a <think>...</think> block is still removed if a model writes one.
Sampling: the values the model card recommends (temperature 0.7, top_p 0.8, top_k 20).

check (server up and serving the model):
    python -m no_flow_local.llm_local --url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507
"""
import json
import re
import time
import urllib.error
import urllib.request
from argparse import ArgumentParser

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_URL = "http://127.0.0.1:8000/v1"
THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def clean(text):
    return THINK.sub("", text or "").replace("<think>", "").replace("</think>", "").strip()


def server_models(url, timeout=5):
    """Model ids the server serves, or None if it does not answer."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=timeout) as r:
            return [m["id"] for m in json.loads(r.read().decode())["data"]]
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        return None


def wait_server(url, model, timeout=1800, proc=None, every=10):
    """Wait until the server serves `model` (the first start downloads the weights: minutes). Stops at once if the
    server process `proc` ended. -> seconds waited"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        names = server_models(url)
        if names is not None:
            if model not in names:
                raise SystemExit(f"the LLM server at {url} serves {names}, not {model}")
            return time.time() - t0
        if proc is not None and proc.poll() is not None:
            raise SystemExit(f"the LLM server stopped (exit code {proc.returncode}) before it was ready: see its log")
        time.sleep(every)
    raise SystemExit(f"the LLM server at {url} was not ready after {timeout} s")


class LocalChat:
    """Chat request to a local OpenAI-compatible server. Same constructor as OpenRouterChat(key, min_interval=...)
    so that commentary/no_flow_v2.py can use it unchanged."""
    backend = "local"

    def __init__(self, api_key=None, timeout=120, retries=3, min_interval=0.0, url=DEFAULT_URL, top_p=0.8, top_k=20,
                 seed=None):
        self.url = url.rstrip("/") + "/chat/completions"
        self.timeout, self.retries, self.top_p, self.top_k, self.seed = timeout, retries, top_p, top_k, seed
        self.calls, self.seconds = 0, 0.0

    def text(self, model, system, message, temperature=0.7, max_tokens=200):
        body = {"model": model, "temperature": temperature, "max_tokens": max_tokens, "top_p": self.top_p,
                "top_k": self.top_k,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": message}]}
        if self.seed is not None:
            body["seed"] = self.seed
        for attempt in range(self.retries + 1):
            t0 = time.time()
            req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode())
                self.calls += 1
                self.seconds += time.time() - t0
                return clean(data["choices"][0]["message"].get("content"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code >= 500 and attempt < self.retries:
                    time.sleep(3)
                    continue
                raise RuntimeError(f"local LLM HTTP {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < self.retries:
                    time.sleep(5)
                    continue
                # the server is gone: stop the run (a silent fall-back to the templates for the rest of the match
                # would look like a finished run)
                raise SystemExit(f"the local LLM server does not answer any more ({self.url}): {e}") from None
        raise RuntimeError("local LLM: too many retries")


class HFChat:
    """The model in this process (transformers). Loaded at the first call."""
    backend = "hf"

    def __init__(self, api_key=None, min_interval=0.0, model_path=None, top_p=0.8, top_k=20, seed=None, **_):
        self.model_path, self.top_p, self.top_k, self.seed = model_path, top_p, top_k, seed
        self.tok = self.model = None
        self.calls, self.seconds = 0, 0.0

    def _load(self, model):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name = self.model_path or model
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", device_map="cuda").eval()
        if self.seed is not None:
            torch.manual_seed(self.seed)
        print(f"  local LLM (transformers): {name} on {self.model.device}")

    def text(self, model, system, message, temperature=0.7, max_tokens=200):
        import torch
        if self.model is None:
            self._load(model)
        t0 = time.time()
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": message}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                      temperature=temperature or None, top_p=self.top_p, top_k=self.top_k,
                                      pad_token_id=self.tok.eos_token_id)
        self.calls += 1
        self.seconds += time.time() - t0
        return clean(self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    p = ArgumentParser(description="Check a local LLM server with one short request")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--model", default=DEFAULT_MODEL)
    a = p.parse_args()
    print("models:", server_models(a.url))
    print(a.model, "->", LocalChat(url=a.url).text(a.model, "Answer with one word.", "Say OK.", 0.0, max_tokens=5))
