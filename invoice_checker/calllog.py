"""One JSON line per model call. Contract text stays out of the log; a hash identifies the prompt."""
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

# US dollars per million tokens (input, output). Local models cost nothing per call.
PRICES = {"claude-opus-5-6": (4.00, 20.00), "claude-sonnet-5-6": (2.00, 10.00), "claude-haiku-5-5": (0.10, 0.50)}


class CallLog:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, *, purpose, model, started, prompt, input_tokens=0, output_tokens=0, stop=None, error=None):
        price_in, price_out = PRICES.get(model, (0, 0))
        entry = {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "purpose": purpose, "model": model,
            "seconds": round(time.monotonic() - started, 2),
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "cost_usd": round((input_tokens * price_in + output_tokens * price_out) / 1e6, 6),
            "stop": stop, "error": error,
            "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:12],
        }
        with self.path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def summary(self) -> list[dict]:
        if not self.path.exists():
            return []
        groups: dict[tuple, list[dict]] = {}
        for line in self.path.read_text().splitlines():
            e = json.loads(line)
            groups.setdefault((e["model"], e["purpose"]), []).append(e)
        out = []
        for (model, purpose), es in sorted(groups.items()):
            secs = sorted(e["seconds"] for e in es)
            out.append({
                "model": model, "purpose": purpose, "calls": len(es),
                "errors": sum(e["error"] is not None for e in es),
                "p50_seconds": secs[len(secs) // 2],
                "p95_seconds": secs[min(len(secs) - 1, int(len(secs) * 0.95))],
                "input_tokens": sum(e["input_tokens"] for e in es),
                "output_tokens": sum(e["output_tokens"] for e in es),
                "cost_usd": round(sum(e["cost_usd"] for e in es), 4),
            })
        return out
