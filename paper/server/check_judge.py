"""One small request to the Qwen3 judge before a long run (v8.17): prints the status, never the key.

usage: python paper/server/check_judge.py      (reads QWEN_API_URL, QWEN_API_KEY, QWEN_MODEL)
"""
import os
import sys

import requests

url, key, model = (os.environ.get(k) for k in ("QWEN_API_URL", "QWEN_API_KEY", "QWEN_MODEL"))
if not (url and key and model):
    sys.exit("set QWEN_API_URL, QWEN_API_KEY and QWEN_MODEL first (see paper/server/config.sh)")
print(f"judge: {model} at {url} (key set, {len(key)} characters)")
r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, timeout=90,
                  json={"model": model, "max_tokens": 5,
                        "messages": [{"role": "user", "content": "Reply with the word OK."}]})
if not r.ok:
    sys.exit(f"judge NOT reachable: HTTP {r.status_code} {r.text[:200]}")
print(f"judge OK: answered {r.json()['choices'][0]['message']['content']!r}")
