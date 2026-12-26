"""The tool loop and its guard rails, driven by scripted models so that no real model is needed."""
import json

import httpx2
import pytest

from invoice_checker import generate
from invoice_checker.assistant import Assistant
from invoice_checker.billing import Billing
from invoice_checker.calllog import CallLog
from invoice_checker.extract import Extraction, extract_terms
from invoice_checker.llm import ClaudeBackend, ModelError
from invoice_checker.retrieve import ClauseIndex, split_clauses
from invoice_checker.terms import ContractTerms


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    truth = generate.generate(d, 6, 1, False)
    contracts = {p.stem: p.read_text() for p in (d / "contracts").glob("*.txt")}
    terms = {c: Extraction(ContractTerms.model_validate(t["terms"]), 1) for c, t in truth["contracts"].items()}
    inv = next(i for i, t in truth["invoices"].items() if t["cause"] != "none")
    return Billing(d), ClauseIndex(contracts), terms, inv, truth["invoices"][inv], contracts


class Scripted:
    def __init__(self, *steps):
        self.steps, self.results = steps, []

    def run_tools(self, system, question, tools, call, done, max_turns=8):
        for name, args in self.steps:
            self.results.append(call(name, args))
        if not done():
            raise ModelError("no finding")


def finding(t, **changes):
    status = "overbilled" if float(t["billed"]) > float(t["expected"]) else "underbilled"
    return "submit_finding", {"status": status, "expected_total": t["expected"], "cause": t["cause"], "clause_id": t["clause"], "explanation": "x", **changes}


def test_wrong_amount_and_made_up_clause_are_sent_back(data):
    billing, index, terms, inv, t, _ = data
    model = Scripted(("check_invoice", {"invoice_id": inv}), finding(t, expected_total="1.00", clause_id="99"), finding(t))
    f = Assistant(model, billing, index, terms).explain(inv)
    assert len(f.rejected) == 2 and f.expected_total == t["expected"] and f.clause_id == t["clause"]


def test_bad_tool_calls_return_an_error_instead_of_crashing(data):
    billing, index, terms, inv, t, _ = data
    model = Scripted(("check_invoice", {"invoice_id": "INV-999-01"}), ("search_contract", {"customer_id": "nope", "query": "x"}), ("other", {}), finding(t))
    Assistant(model, billing, index, terms).explain(inv)
    assert [ok for _, ok in model.results] == [False, False, False, True]


def test_every_clause_becomes_one_chunk(data):
    contracts = data[-1]
    for text in contracts.values():
        ids = [i for i, _ in split_clauses(text)]
        assert ids[0] == "1" and len(ids) == len(set(ids)) >= 9
        assert ("A2" in ids) == ("AMENDMENT" in text)


def claude(replies, log):
    """The real Anthropic SDK with the network replaced, to check what is sent and how replies are read."""
    import anthropic
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        stop, content = replies.pop(0)
        return httpx2.Response(200, json={"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6", "content": content,
                                          "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 100}})
    client = anthropic.Anthropic(api_key="test", http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    return ClaudeBackend(log, client=client), sent


def test_claude_extraction_request_and_log(data, tmp_path):
    _, _, terms, _, _, contracts = data
    cid = next(c for c, x in terms.items() if x.terms.pricing_amendment)
    want = terms[cid].terms
    agreement = want.model_dump(mode="json", exclude={"pricing_amendment"}) | {"band_rule": "x"}
    a = want.pricing_amendment.model_dump(mode="json")
    changes = [n for n, k in (("rates", "tiers"), ("minimum", "monthly_minimum"), ("discount", "discount_percent")) if a[k] is not None]
    log = CallLog(tmp_path / "calls.jsonl")
    reply = lambda x: ("end_turn", [{"type": "text", "text": json.dumps(x)}])
    backend, sent = claude([reply(agreement), reply(a | {"changes": changes})], log)
    assert extract_terms(backend, contracts[cid]).terms == want
    assert "AMENDMENT NO. 1" not in sent[0]["messages"][0]["content"] and "AMENDMENT NO. 1" in sent[1]["messages"][0]["content"]
    assert sent[0]["output_config"]["format"]["type"] == "json_schema" and sent[0]["output_config"]["effort"] == "medium"
    row = log.summary()[0]
    assert row["calls"] == 2 and row["cost_usd"] == 0.012  # 2 x (1,000 x $4/M + 100 x $20/M)
    assert want.customer_name not in log.path.read_text()


def test_claude_tool_loop(data, tmp_path):
    billing, index, terms, inv, t, _ = data
    use = lambda i, step: {"type": "tool_use", "id": f"toolu_{i}", "name": step[0], "input": step[1]}
    backend, sent = claude([("tool_use", [use(1, ("check_invoice", {"invoice_id": inv}))]), ("tool_use", [use(2, finding(t))])], CallLog(tmp_path / "c.jsonl"))
    f = Assistant(backend, billing, index, terms).explain(inv)
    assert f.tool_calls == ["check_invoice", "submit_finding"]
    assert sent[1]["messages"][-1]["content"][0]["tool_use_id"] == "toolu_1"


def test_amendment_clause_is_refused_before_it_takes_effect(data):
    billing, index, terms, _, _, _ = data
    cid = next(c for c, x in terms.items() if x.terms.pricing_amendment)
    inv = next(i for i in billing.invoices(cid) if not billing.check(i, terms[cid].terms).amendment_in_effect)
    a = Assistant(None, billing, index, terms)
    r = billing.check(inv, terms[cid].terms)
    r.billed += 1
    a.check = lambda _: (r, terms[cid])
    args = {"status": r.status, "expected_total": str(r.expected), "cause": r.cause, "clause_id": "A2", "explanation": "x"}
    assert "not in effect" in a.finding_problems(inv, args)[0]
    assert a.finding_problems(inv, args | {"clause_id": "2"}) == []
