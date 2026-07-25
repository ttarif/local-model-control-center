#!/usr/bin/env python3
import json
import urllib.request

BASE = "http://127.0.0.1:8011"

with urllib.request.urlopen(f"{BASE}/health", timeout=10) as response:
    health = json.load(response)
assert health["status"] == "ready", health
assert isinstance(health.get("load_seconds"), (int, float)) and health["load_seconds"] > 0, health

request = urllib.request.Request(
    f"{BASE}/v1/chat/completions",
    data=json.dumps({
        "model": "ornith-1.0-9b",
        "messages": [{"role": "user", "content": "Reply with exactly: api-ready"}],
        "temperature": 0,
        "max_tokens": 96,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=180) as response:
    payload = json.load(response)
message = payload["choices"][0]["message"]
assert "api-ready" in (message.get("content") or ""), payload
print(json.dumps({"health": health, "completion": payload}, indent=2))
