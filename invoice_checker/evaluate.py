"""Scores each stage against truth.json. Finished items are saved, so an interrupted run carries on."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date
from pathlib import Path

from .assistant import Assistant
from .billing import Billing
from .extract import Extraction, extract_terms
from .generate import MONTHS
from .llm import ModelError
from .retrieve import ClauseIndex
from .terms import ContractTerms, terms_for_month

# (what the clause is about, question). None of them were written by looking at search results.
QUESTIONS = [
    ("fees", "What does the customer pay per unit at each level of use?"),
    ("minimum", "Is there a floor on what we bill in a quiet month?"),
    ("discount", "Do they get money off their usage?"),
    ("metering", "What happens if the same event is logged twice?"),
    ("payment", "How long does the customer have to pay?"),
    ("late", "What do we charge when they pay after the due date?"),
    ("service_levels", "What happens if the platform goes down?"),
    ("liability", "What is the most either side can be sued for?"),
    ("term", "How long does the contract last and can prices go up afterwards?"),
    ("termination", "How can someone cancel the agreement?"),
]


def load(data: Path):
    contracts = {p.stem: p.read_text() for p in sorted((data / "contracts").glob("*.txt"))}
    return contracts, json.loads((data / "truth.json").read_text())


def cached(path: Path, keys, make, workers):
    """Run make(key) for keys not yet in the JSON file at `path`."""
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = [k for k in keys if k not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        for k, v in zip(todo, pool.map(make, todo)):
            done[k] = v
            path.write_text(json.dumps(done, indent=1, sort_keys=True, default=str))
            print(".", end="", flush=True)
    return {k: done[k] for k in keys}


def extract_all(backend, contracts, out: Path, workers) -> dict[str, Extraction]:
    def one(cid):
        x = extract_terms(backend, contracts[cid])
        return {"terms": x.terms and x.terms.model_dump(mode="json"), "attempts": x.attempts, "review_reasons": x.review_reasons}
    raw = cached(out / "extractions.json", contracts, one, workers)
    return {c: Extraction(x["terms"] and ContractTerms.model_validate(x["terms"]), x["attempts"], x["review_reasons"]) for c, x in raw.items()}


def pct(n, d):
    return {"right": n, "of": d, "percent": round(100 * n / d, 1) if d else None}


def field_results(got: ContractTerms | None, want: ContractTerms) -> dict[str, bool]:
    """Compares the terms in force each month, so two ways of writing the same deal both count as right."""
    names = ["customer_name", "currency", "pricing_model", "tiers", "monthly_minimum", "discount_percent"]
    if got is None:
        return dict.fromkeys(names, False)
    res = {"customer_name": got.customer_name.strip() == want.customer_name, "currency": got.currency == want.currency}
    pairs = [(terms_for_month(got, m), terms_for_month(want, m)) for m in MONTHS]
    for n in names[2:]:
        if n == "tiers":
            res[n] = all([(t.up_to, t.unit_price) for t in g.tiers] == [(t.up_to, t.unit_price) for t in w.tiers] for g, w in pairs)
        else:
            res[n] = all(getattr(g, n) == getattr(w, n) for g, w in pairs)
    return res


def score_extraction(ex, truth):
    rows = {c: field_results(x.terms, ContractTerms.model_validate(truth["contracts"][c]["terms"])) for c, x in ex.items()}
    fields = list(next(iter(rows.values())))
    right = {c for c, r in rows.items() if all(r.values())}
    flagged = {c for c, x in ex.items() if x.review_reasons}
    return {
        "contracts_fully_right": pct(len(right), len(rows)),
        "fields_right": pct(sum(sum(r.values()) for r in rows.values()), len(rows) * len(fields)),
        "by_field": {f: pct(sum(r[f] for r in rows.values()), len(rows)) for f in fields},
        "wrong_contracts": {c: [f for f, ok in r.items() if not ok] for c, r in rows.items() if c not in right},
        "needed_second_attempt": sum(x.attempts > 1 for x in ex.values()),
        "flagged_for_review": {"wrong_and_flagged": len(flagged - right), "right_but_flagged": len(flagged & right), "wrong_not_flagged": len(set(rows) - right - flagged)},
    }


def score_invoices(billing, ex, truth):
    tp = fp = fn = amount = cause = unread = 0
    for inv, t in truth["invoices"].items():
        bad, terms = t["cause"] != "none", ex[t["customer_id"]].terms
        if terms is None:
            unread += 1
            fn += bad
            continue
        r = billing.check(inv, terms)
        amount += str(r.expected) == t["expected"]
        cause += r.cause == t["cause"]
        tp += bad and r.status != "correct"
        fn += bad and r.status == "correct"
        fp += not bad and r.status != "correct"
    n = len(truth["invoices"])
    return {"errors_found": pct(tp, tp + fn), "flags_that_were_real": pct(tp, tp + fp),
            "expected_total_right": pct(amount, n), "cause_right": pct(cause, n), "contract_unreadable": unread}


def score_retrieval(index, truth):
    methods = {"keyword": index.bm25} | ({"embeddings": index.by_meaning, "both": index.hybrid} if index.embed else {})
    out = {}
    for name, rank in methods.items():
        top1 = top3 = n = 0
        for cid, t in truth["contracts"].items():
            for kind, q in QUESTIONS:
                want = {t["clauses"].get(kind)} - {None}
                # When an amendment restates a pricing clause, either version answers the general question.
                if {"rates": "fees", "one_rate": "fees"}.get(t["change"], t["change"]) == kind:
                    want.add(t["clauses"]["amendment"])
                if not want:
                    continue
                ids = rank(cid, q)
                n, top1, top3 = n + 1, top1 + (ids[0] in want), top3 + bool(want & set(ids[:3]))
        out[name] = {"right_clause_first": pct(top1, n), "right_clause_in_top_3": pct(top3, n)}
    return out


def assistant_sample(truth, clean=10):
    """Every invoice with a planted error, plus some correct ones."""
    bad = [i for i, t in truth["invoices"].items() if t["cause"] != "none"]
    good = [i for i, t in truth["invoices"].items() if t["cause"] == "none"]
    return bad + good[:: max(1, len(good) // clean)][:clean]


def score_assistant(assistant, truth, out: Path, workers):
    def one(inv):
        try:
            return asdict(assistant.explain(inv))
        except ModelError as e:
            return {"error": str(e)[:300]}
    ids = assistant_sample(truth)
    res = cached(out / "assistant.json", ids, one, workers)
    bad = [i for i in ids if truth["invoices"][i]["cause"] != "none"]
    ok = lambda i, k: k in res[i] and str(res[i][k]) == str(truth["invoices"][i][{"expected_total": "expected", "cause": "cause", "clause_id": "clause"}[k]])
    return {
        "finished": pct(sum("error" not in res[i] for i in ids), len(ids)),
        "amount_and_cause_right": pct(sum(ok(i, "expected_total") and ok(i, "cause") for i in ids), len(ids)),
        "right_clause_cited": pct(sum(ok(i, "clause_id") for i in bad), len(bad)),
        "answers_sent_back_by_the_checks": sum(bool(res[i].get("rejected")) for i in ids),
        "wrong_clause": {i: {"cited": res[i].get("clause_id"), "right": truth["invoices"][i]["clause"], "cause": truth["invoices"][i]["cause"]} for i in bad if not ok(i, "clause_id")},
    }


def run(backend, embed, data: Path, out: Path, stages, workers=2):
    contracts, truth = load(data)
    billing, index = Billing(data), ClauseIndex(contracts, embed)
    path = out / "scores.json"
    scores = json.loads(path.read_text()) if path.exists() else {}
    scores["model"], scores["data"], scores["date"] = getattr(backend, "model", None), str(data), date.today().isoformat()
    if "retrieval" in stages:
        scores["retrieval"] = score_retrieval(index, truth)
    if {"extraction", "assistant"} & set(stages):
        ex = extract_all(backend, contracts, out, workers)
        scores["extraction"] = score_extraction(ex, truth)
        scores["invoices"] = score_invoices(billing, ex, truth)
    if "assistant" in stages:
        scores["assistant"] = score_assistant(Assistant(backend, billing, index, ex), truth, out, workers)
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores, indent=1))
    return scores
