"""The assistant: the model decides which tools to call, the code does the sums and checks the answer."""
import json
from dataclasses import asdict, dataclass

from .billing import BROKEN_RULE, CAUSES, Billing
from .extract import Extraction
from .retrieve import ClauseIndex

SYSTEM = """You check customer invoices against contracts for a billing team.

For each question:
1. Call check_invoice. It reprices the metered usage and names the likely mistake.
2. If the invoice is wrong, call search_contract to find the clause that states the broken rule. Describe the rule named in check_invoice's broken_rule.
   Clauses A1, A2 and A3 belong to an amendment. When the amendment was ignored, cite the clause that gives the new value, not the one that gives the date. When amendment_in_effect is true, an amendment clause overrides the original clause on the same subject. When it is false, use the original clause.
3. Call submit_finding once. Copy the amounts from check_invoice. Cite the one clause that states the broken rule. In the explanation, tell a non-technical reader in two or three sentences what the contract says, what was billed and what should have been billed.

Never work out an amount yourself."""

TOOLS = [
    {
        "name": "check_invoice",
        "description": "Reprice one invoice from metered usage and the contract terms. Returns the billed and expected totals, the difference, and the likely cause.",
        "input_schema": {"type": "object", "properties": {"invoice_id": {"type": "string", "description": "For example INV-001-07"}},
                         "required": ["invoice_id"], "additionalProperties": False},
    },
    {
        "name": "search_contract",
        "description": "Find the clauses in one customer's contract that best match a description. Returns up to three clauses with their numbers.",
        "input_schema": {"type": "object", "properties": {"customer_id": {"type": "string", "description": "For example C001"},
                                                          "query": {"type": "string", "description": "The rule to look for, in plain words"}},
                         "required": ["customer_id", "query"], "additionalProperties": False},
    },
    {
        "name": "submit_finding",
        "description": "Record the final answer. Call it once, last.",
        "input_schema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["correct", "overbilled", "underbilled"]},
                "expected_total": {"type": "string", "description": "Expected total from check_invoice, digits only, for example 1234.50"},
                "cause": {"type": "string", "enum": list(CAUSES)},
                "clause_id": {"type": ["string", "null"], "description": "Number of the clause that states the broken rule, for example 7 or A2. null if the invoice is correct."},
                "explanation": {"type": "string"},
            },
            "required": ["status", "expected_total", "cause", "clause_id", "explanation"], "additionalProperties": False,
        },
    },
]


@dataclass
class Finding:
    invoice_id: str
    status: str
    expected_total: str
    cause: str
    clause_id: str | None
    explanation: str
    tool_calls: list[str]
    rejected: list[str]


class Assistant:
    def __init__(self, backend, billing: Billing, index: ClauseIndex, extractions: dict[str, Extraction]):
        self.backend, self.billing, self.index, self.extractions = backend, billing, index, extractions

    def check(self, invoice_id: str):
        customer_id = self.billing.invoice(invoice_id)[0]
        ex = self.extractions[customer_id]
        if ex.terms is None:
            raise ValueError(f"The pricing terms of {customer_id} could not be read and need a person: {ex.review_reasons}")
        return self.billing.check(invoice_id, ex.terms), ex

    def explain(self, invoice_id: str) -> Finding:
        used, rejected, accepted = [], [], []

        def call(name: str, args: dict) -> tuple[str, bool]:
            used.append(name)
            try:
                if name == "check_invoice":
                    r, ex = self.check(args["invoice_id"])
                    out = {k: str(v) for k, v in asdict(r).items()}
                    out |= {"status": r.status, "difference": str(r.difference), "cause_meaning": CAUSES[r.cause], "broken_rule": BROKEN_RULE.get(r.cause)}
                    if ex.review_reasons:
                        out["warning"] = ex.review_reasons
                    return json.dumps(out), True
                if name == "search_contract":
                    hits = self.index.search(args["customer_id"], args["query"])
                    return "\n\n".join(f"[clause {i}] {t}" for i, t in hits), True
                if name == "submit_finding":
                    problems = self.finding_problems(invoice_id, args)
                    if problems:
                        rejected.extend(problems)
                        return "Not accepted. " + " ".join(problems), False
                    accepted.append(args)
                    return "Recorded.", True
                return f"Error: there is no tool called {name}", False
            except (KeyError, ValueError) as e:
                return f"Error: {e}", False

        self.backend.run_tools(SYSTEM, f"Check invoice {invoice_id} and explain any mistake.", TOOLS, call, lambda: bool(accepted))
        return Finding(invoice_id=invoice_id, tool_calls=used, rejected=rejected, **accepted[0])

    def finding_problems(self, invoice_id: str, a: dict) -> list[str]:
        """The model's answer must agree with the billing code and cite a clause that exists."""
        missing = [k for k in TOOLS[-1]["input_schema"]["required"] if k not in a]
        if missing:
            return [f"Missing: {', '.join(missing)}."]
        r, _ = self.check(invoice_id)
        problems = []
        if a["status"] != r.status:
            problems.append(f"status must be {r.status}, as check_invoice returned.")
        if str(a["expected_total"]).replace(",", "") != str(r.expected):
            problems.append(f"expected_total must be {r.expected}, as check_invoice returned.")
        if a["cause"] != r.cause:
            problems.append(f"cause must be {r.cause}, as check_invoice returned.")
        if r.status != "correct":
            clause, known = a["clause_id"], {i for i, _ in self.index.clauses[r.customer_id]}
            if clause not in known:
                problems.append(f"clause_id must be one of the clause numbers returned by search_contract, not {clause!r}.")
            elif clause.startswith("A") and not r.amendment_in_effect:
                problems.append(f"Clause {clause} belongs to an amendment that was not in effect for this invoice. Cite the original clause.")
            elif r.cause == "amendment_ignored" and not clause.startswith("A"):
                problems.append("The mistake is that the amendment was ignored, so cite the amendment clause that makes the change.")
        return problems
