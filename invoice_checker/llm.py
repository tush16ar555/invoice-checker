"""Two interchangeable model backends with the same two methods.

  extract(system, text, schema)          -> a validated pydantic object
  run_tools(system, question, tools, …)  -> lets the model call tools until it is done

ClaudeBackend uses the Anthropic SDK. LocalBackend talks to any server that offers
/v1/chat/completions (such as llama.cpp), so the project runs without an API key.
"""
import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable

from pydantic import BaseModel, ValidationError

from .calllog import CallLog


class ModelError(RuntimeError):
    """The model answered, but the answer is not usable."""


class BackendDown(RuntimeError):
    """The model could not be reached or refused the request. Never counted as a wrong answer."""


class LocalBackend:
    def __init__(self, log: CallLog, url=None, model=None):
        self.log = log
        self.url = (url or os.environ.get("LOCAL_LLM_URL", "http://localhost:8081")).rstrip("/")
        self.model = model or os.environ.get("LOCAL_LLM_MODEL", "qwen3.5:4b")

    def _chat(self, purpose, messages, **extra):
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": 1500,
                # Two spellings of "answer without a long hidden reasoning step": llama.cpp's and Ollama's.
                "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none", **extra}
        prompt, started = json.dumps(messages), time.monotonic()
        req = urllib.request.Request(f"{self.url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                data = json.load(resp)
        except (urllib.error.URLError, TimeoutError) as e:
            detail = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else str(e)
            self.log.record(purpose=purpose, model=self.model, started=started, prompt=prompt, error=detail)
            raise BackendDown(f"Local model call failed: {detail}") from e
        choice, usage = data["choices"][0], data.get("usage", {})
        self.log.record(purpose=purpose, model=self.model, started=started, prompt=prompt, stop=choice["finish_reason"],
                        input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0))
        if choice["finish_reason"] == "length":
            raise ModelError("The answer was cut off at the token limit")
        return choice["message"]

    def extract(self, system: str, text: str, schema: type[BaseModel]) -> BaseModel:
        msg = self._chat("extract", [{"role": "system", "content": system}, {"role": "user", "content": text}],
                         response_format={"type": "json_schema", "json_schema": {"name": schema.__name__, "strict": True, "schema": schema.model_json_schema()}})
        try:
            return schema.model_validate_json(msg["content"])
        except ValidationError as e:
            raise ModelError(f"Output does not fit the schema: {e}") from e

    def run_tools(self, system: str, question: str, tools: list[dict], call: Callable[[str, dict], tuple[str, bool]], done: Callable[[], bool], max_turns=8):
        specs = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in tools]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        for _ in range(max_turns):
            msg = self._chat("assistant", messages, tools=specs)
            calls = msg.get("tool_calls") or []
            messages.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": calls} if calls else {})})
            for c in calls:
                try:
                    result, _ = call(c["function"]["name"], json.loads(c["function"]["arguments"]))
                except json.JSONDecodeError:
                    result = "Error: the arguments were not valid JSON."
                messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": result})
            if done():
                return
            if not calls:
                messages.append({"role": "user", "content": "Finish by calling submit_finding."})
        raise ModelError(f"No finding after {max_turns} turns")


class ClaudeBackend:
    # Lets the API answer with a fallback model if a safety classifier declines a request by mistake.
    FALLBACK = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    def __init__(self, log: CallLog, model=None, client=None):
        import anthropic  # only needed for this backend
        self.log = log
        self.model = model or os.environ.get("CLAUDE_MODEL", "claude-opus-5-6")
        self.client = client or anthropic.Anthropic()
        self.api_error = anthropic.APIError

    def _send(self, purpose, method, **params):
        prompt, started = str(params["messages"]), time.monotonic()
        try:
            resp = method(model=self.model, max_tokens=16000, output_config={"effort": "medium"}, **self.FALLBACK, **params)
        except (self.api_error, ValidationError) as e:
            self.log.record(purpose=purpose, model=self.model, started=started, prompt=prompt, error=f"{type(e).__name__}: {e}"[:300])
            raise (ModelError if isinstance(e, ValidationError) else BackendDown)(str(e)) from e
        self.log.record(purpose=purpose, model=self.model, started=started, prompt=prompt, stop=resp.stop_reason,
                        input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens)
        return resp

    def extract(self, system: str, text: str, schema: type[BaseModel]) -> BaseModel:
        resp = self._send("extract", self.client.beta.messages.parse, system=system,
                          messages=[{"role": "user", "content": text}], output_format=schema)
        if resp.stop_reason != "end_turn" or resp.parsed_output is None:
            raise ModelError(f"No usable output: {resp.stop_reason}")
        return resp.parsed_output

    def run_tools(self, system: str, question: str, tools: list[dict], call: Callable[[str, dict], tuple[str, bool]], done: Callable[[], bool], max_turns=8):
        specs = [{**t, "strict": True} for t in tools]
        messages = [{"role": "user", "content": question}]
        for _ in range(max_turns):
            resp = self._send("assistant", self.client.beta.messages.create, system=system, tools=specs, messages=messages)
            if resp.stop_reason not in ("tool_use", "end_turn"):
                raise ModelError(f"Stopped early: {resp.stop_reason}")
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for b in resp.content:
                if b.type == "tool_use" and resp.stop_reason == "tool_use":
                    text, ok = call(b.name, b.input)
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": text, "is_error": not ok})
            if done():
                return
            messages.append({"role": "user", "content": results or "Finish by calling submit_finding."})
        raise ModelError(f"No finding after {max_turns} turns")


def get_backend(name: str, log: CallLog):
    return {"claude": ClaudeBackend, "local": LocalBackend}[name](log)
