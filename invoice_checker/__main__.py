import argparse
import json
from pathlib import Path

from . import evaluate, generate
from .assistant import Assistant
from .billing import Billing
from .calllog import CallLog
from .extract import extract_terms
from .llm import get_backend
from .retrieve import ClauseIndex, Embedder


def main():
    p = argparse.ArgumentParser(prog="invoice_checker")
    p.add_argument("--backend", choices=["claude", "local"], default="local")
    p.add_argument("--no-embeddings", action="store_true", help="search clauses by keyword only")
    p.add_argument("--log", type=Path, default=Path("results/calls.jsonl"))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate", help="write the synthetic data")
    c = sub.add_parser("check", help="check one invoice and explain it")
    c.add_argument("invoice_id")
    c.add_argument("--data", type=Path, default=Path("data/test"))
    e = sub.add_parser("evaluate", help="score against the known answers")
    e.add_argument("--set", choices=["dev", "test"], default="test")
    e.add_argument("--stages", nargs="+", choices=["retrieval", "extraction", "assistant"], default=["retrieval", "extraction", "assistant"])
    e.add_argument("--workers", type=int, default=2)
    e.add_argument("--out", type=Path)
    sub.add_parser("report", help="calls, errors, speed and cost from the log")
    a = p.parse_args()

    log = CallLog(a.log)
    if a.cmd == "generate":
        return generate.main()
    if a.cmd == "report":
        for row in log.summary():
            print(json.dumps(row))
        return
    embed = None if a.no_embeddings else Embedder()
    if a.cmd == "evaluate":
        needs_model = set(a.stages) & {"extraction", "assistant"}
        backend = get_backend(a.backend, log) if needs_model else None
        out = a.out or Path("results") / f"{a.set}-{a.backend}"
        print("\n" + json.dumps(evaluate.run(backend, embed, Path("data") / a.set, out, a.stages, a.workers), indent=1))
        return
    contracts, _ = evaluate.load(a.data)
    billing, backend = Billing(a.data), get_backend(a.backend, log)
    cid = billing.invoice(a.invoice_id)[0]
    ex = extract_terms(backend, contracts[cid])
    f = Assistant(backend, billing, ClauseIndex({cid: contracts[cid]}, embed), {cid: ex}).explain(a.invoice_id)
    print(f"{f.invoice_id}: {f.status}. Should be {f.expected_total}. Cause: {f.cause}. Clause: {f.clause_id}\n\n{f.explanation}")
    for reason in ex.review_reasons:
        print("Needs a look:", reason)


if __name__ == "__main__":
    main()
