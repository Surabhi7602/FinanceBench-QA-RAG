"""Provider-agnostic LLM client (any OpenAI-compatible chat endpoint).

The same code runs against vLLM on PACE ICE, Ollama on a laptop, or a free hosted API. Pick a provider
with --provider / LLM_PROVIDER, and override anything with environment variables:

    LLM_PROVIDER   vllm | ollama | gemini | groq | openrouter        (default: ollama)
    LLM_MODEL      model name as the server knows it                (e.g. Qwen/Qwen3-32B, qwen3:14b)
    LLM_BASE_URL   override the preset URL                          (e.g. http://gpu-node:8000/v1)
    LLM_API_KEY    override the preset key variable
    LLM_EXTRA_BODY JSON passed through to the server, e.g. to turn Qwen3 thinking off on vLLM:
                   '{"chat_template_kwargs": {"enable_thinking": false}}'

Usage from code:
    from llm import LLM
    llm = LLM()                                    # reads the environment
    text = llm.chat([{"role": "user", "content": "hi"}])
    obj  = llm.chat_json(messages, schema)         # dict, validated against required keys
    outs = llm.map(fn, items, workers=8)           # parallel batch

Quick test:
    python llm.py --provider ollama --model qwen3:8b "What is 2+2?"
    python llm.py --provider ollama --model qwen3:8b --json "Give the capital of France"

Responses are cached on disk (artifacts/llm_cache/) keyed by provider URL, model, messages and settings,
so reruns are free, reproducible and do not spend free-tier rate limits twice.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from common import ARTIFACTS

PRESETS = {
    #  name        base_url                                                      key env var          needs key
    "vllm":       ("http://localhost:8000/v1",                                  "VLLM_API_KEY",       False),
    "ollama":     ("http://localhost:11434/v1",                                 "OLLAMA_API_KEY",     False),
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY",     True),
    "groq":       ("https://api.groq.com/openai/v1",                            "GROQ_API_KEY",       True),
    "openrouter": ("https://openrouter.ai/api/v1",                              "OPENROUTER_API_KEY", True),
}
CACHE_DIR = ARTIFACTS / "llm_cache"
THINK_RE = re.compile(r"<think>.*?</think>", re.S)          # Qwen3 / DeepSeek reasoning blocks
FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)


class LLMError(RuntimeError):
    def __init__(self, msg, raw=None):
        super().__init__(msg)
        self.raw = raw            # last unparseable reply, so callers can salvage what is in it


class LLM:
    def __init__(self, provider=None, model=None, base_url=None, api_key=None, temperature=0.0,
                 max_tokens=4096, timeout=600, retries=5, cache=True, extra_body=None):
        self.provider = provider or os.environ.get("LLM_PROVIDER", "ollama")
        if self.provider not in PRESETS:
            raise ValueError(f"unknown provider {self.provider!r}; choose from {sorted(PRESETS)}")
        url, key_var, needs_key = PRESETS[self.provider]
        self.base_url = base_url or os.environ.get("LLM_BASE_URL", url)
        self.model = model or os.environ.get("LLM_MODEL")
        if not self.model:
            raise ValueError("no model given: pass model=... or set LLM_MODEL")
        key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get(key_var)
        if needs_key and not key:
            raise ValueError(f"provider {self.provider!r} needs an API key in ${key_var} (or $LLM_API_KEY)")
        self.temperature, self.max_tokens, self.retries, self.use_cache = temperature, max_tokens, retries, cache
        self.extra_body = extra_body if extra_body is not None else json.loads(os.environ.get("LLM_EXTRA_BODY", "{}"))
        self._json_mode = "schema"   # downgraded automatically if the server rejects it

        from openai import OpenAI
        self.client = OpenAI(base_url=self.base_url, api_key=key or "not-needed", timeout=timeout, max_retries=0)

    # ------------------------------------------------------------------ core call
    def _cache_path(self, payload):
        h = hashlib.sha256(json.dumps([self.base_url, payload], sort_keys=True).encode()).hexdigest()
        return CACHE_DIR / h[:2] / f"{h}.json"

    def _create(self, messages, response_format=None, **overrides):
        payload = {"model": self.model, "messages": messages,
                   "temperature": overrides.get("temperature", self.temperature),
                   "max_tokens": overrides.get("max_tokens", self.max_tokens)}
        if response_format:
            payload["response_format"] = response_format
        if self.extra_body:
            payload["extra_body"] = self.extra_body

        path = self._cache_path(payload)
        if self.use_cache and path.exists():
            return json.loads(path.read_text())["content"]

        last = None
        for attempt in range(self.retries):
            try:
                resp = self.client.chat.completions.create(**payload)
                content = resp.choices[0].message.content or ""
                break
            except Exception as e:                       # rate limits, timeouts, 5xx: back off and retry
                status = getattr(e, "status_code", None)
                if status is not None and 400 <= status < 500 and status != 429:
                    raise                                  # bad request: retrying will not help
                last = e
                time.sleep(min(60, 2 ** attempt * 2))
        else:
            raise LLMError(f"{self.provider}/{self.model} failed after {self.retries} attempts: {last!r}")

        if self.use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"payload": payload, "content": content}, ensure_ascii=False))
        return content

    # ------------------------------------------------------------------ public API
    def chat(self, messages, **overrides):
        """Plain text reply, with any <think> block removed."""
        return THINK_RE.sub("", self._create(messages, **overrides)).strip()

    def chat_json(self, messages, schema, name="response", **overrides):
        """Structured reply as a dict. Tries server-enforced JSON schema, then JSON mode, then prompt-only;
        always parses defensively and checks the schema's required keys (one repair retry)."""
        required = schema.get("required", [])
        for _ in range(2):
            raw = self._json_request(messages, schema, name, **overrides)
            try:
                obj = parse_json(raw)
                missing = [k for k in required if k not in obj]
                if not missing:
                    return obj
                problem = f"missing keys {missing}"
            except ValueError as e:
                problem = str(e)
            # cap the echoed reply: a degenerate (looping) reply can be 100k+ characters
            messages = messages + [{"role": "assistant", "content": raw[:4000]},
                                   {"role": "user", "content": f"Your reply was not valid ({problem}). "
                                    "Reply again with ONLY a JSON object that matches the schema."}]
        raise LLMError(f"no valid JSON after repair: {problem}", raw=raw)

    def _json_request(self, messages, schema, name, **overrides):
        while True:
            try:
                if self._json_mode == "schema":
                    fmt = {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}}
                    return self._create(messages, response_format=fmt, **overrides)
                if self._json_mode == "object":
                    return self._create(_with_schema_hint(messages, schema), response_format={"type": "json_object"}, **overrides)
                return self._create(_with_schema_hint(messages, schema), **overrides)
            except Exception as e:
                status = getattr(e, "status_code", None)
                if status in (400, 404, 422) and self._json_mode != "none":   # server lacks this feature
                    self._json_mode = {"schema": "object", "object": "none"}[self._json_mode]
                    continue
                raise

    def map(self, fn, items, workers=8):
        """Run fn over items in parallel threads (vLLM/hosted APIs batch concurrent requests)."""
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, items))

    def __repr__(self):
        return f"LLM({self.provider}, {self.model}, {self.base_url})"


def _with_schema_hint(messages, schema):
    hint = ("\n\nRespond with ONLY a JSON object (no prose, no code fences) matching this JSON schema:\n"
            + json.dumps(schema))
    msgs = [dict(m) for m in messages]
    msgs[-1]["content"] = msgs[-1]["content"] + hint
    return msgs


def parse_json(text):
    """Extract the first JSON object from a model reply (handles <think> blocks, code fences, extra prose)."""
    text = FENCE_RE.sub("", THINK_RE.sub("", text)).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start < 0:
            raise ValueError("no JSON object in reply")
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("reply is JSON but not an object")
    return obj


def main():
    ap = argparse.ArgumentParser(description="Smoke-test an LLM provider.")
    ap.add_argument("prompt")
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--json", action="store_true", help="request a structured {answer, confidence} reply")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    llm = LLM(provider=args.provider, model=args.model, cache=not args.no_cache)
    print(llm, file=sys.stderr)
    t0 = time.time()
    msgs = [{"role": "user", "content": args.prompt}]
    if args.json:
        schema = {"type": "object", "additionalProperties": False, "required": ["answer", "confidence"],
                  "properties": {"answer": {"type": "string"},
                                 "confidence": {"type": "string", "enum": ["low", "medium", "high"]}}}
        print(json.dumps(llm.chat_json(msgs, schema), indent=2))
        print(f"(json mode used: {llm._json_mode})", file=sys.stderr)
    else:
        print(llm.chat(msgs))
    print(f"({time.time() - t0:.1f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
