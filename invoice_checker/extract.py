"""Contract text in, checked pricing terms out.

The agreement and its amendment are read in two separate calls. Reading both at once, the
small local model kept writing the amended prices into the original terms.
"""
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from .llm import ModelError
from .terms import ContractTerms, PricingAmendment, Tier, structural_problems, ungrounded_numbers

TIER_RULES = """- tiers: one entry per price band, lowest first. up_to is the last unit of the band, counted from the start of the month. When the contract gives band sizes ("first 20,000", "next 30,000"), add them up: up_to is 20000, then 50000. The last band has no limit, so its up_to is null.
- price and per_units: "$8.00 per 1,000 calls" is price 8.0 and per_units 1000. "$0.0080 per unit" is price 0.008 and per_units 1. Never convert a price."""

AGREEMENT_PROMPT = f"""You read software contracts and record their pricing terms as JSON.

{TIER_RULES}
- band_rule: copy the sentence that says how the bands are applied, word for word.
- pricing_model: decide from band_rule. "graduated" means that units in a lower band keep that band's price when usage goes higher. "volume" means that the month's total picks one rate and every unit is charged at it.
- monthly_minimum: the least the customer pays for a month. null when there is none.
- discount_percent: the reduction taken off usage charges on every invoice. 0 when there is none. Service credits, late-payment interest, early-payment rebates, renewal increases and liability limits are not discounts."""

AMENDMENT_PROMPT = f"""You read amendments to software contracts and record what they change as JSON. You get the original pricing terms and the text of the amendment.

- changes: which of "rates", "minimum" and "discount" the amendment gives a new value for. Leave the list empty when it changes none of them.
- effective_date: the first day the amendment applies, as YYYY-MM-DD.
- monthly_minimum: the new minimum, or null when it does not change.
- discount_percent: the new discount, or null when it does not change.
- When the rates change, tiers lists every band: the new rate where it changed and the original rate elsewhere. Otherwise tiers is null.
{TIER_RULES}"""


class Agreement(BaseModel):
    """What the model fills in for the original agreement."""
    customer_name: str
    currency: Literal["USD", "EUR", "GBP", "INR"]
    band_rule: str = Field(description="The sentence that says how the bands are applied, copied word for word.")
    pricing_model: Literal["graduated", "volume"]
    tiers: list[Tier]
    monthly_minimum: float | None
    discount_percent: float


class Amendment(BaseModel):
    """What the model fills in for the amendment."""
    changes: list[Literal["rates", "minimum", "discount"]]
    effective_date: date
    tiers: list[Tier] | None
    monthly_minimum: float | None
    discount_percent: float | None


@dataclass
class Extraction:
    terms: ContractTerms | None
    attempts: int
    review_reasons: list[str] = field(default_factory=list)


def read_contract(backend, text: str, note: str) -> ContractTerms:
    main, *rest = re.split(r"^(?=AMENDMENT NO\.)", text, maxsplit=1, flags=re.M)
    base = backend.extract(AGREEMENT_PROMPT, f"<contract>\n{main}\n</contract>{note}", Agreement)
    amendment = None
    if rest:
        original = base.model_dump_json(include={"tiers", "monthly_minimum", "discount_percent"})
        a = backend.extract(AMENDMENT_PROMPT, f"<original_terms>\n{original}\n</original_terms>\n<amendment>\n{rest[0]}\n</amendment>{note}", Amendment)
        if a.changes:
            amendment = PricingAmendment(
                effective_date=a.effective_date,
                tiers=a.tiers if "rates" in a.changes else None,
                monthly_minimum=a.monthly_minimum if "minimum" in a.changes else None,
                discount_percent=a.discount_percent if "discount" in a.changes else None,
            )
    return ContractTerms(**base.model_dump(exclude={"band_rule"}), pricing_amendment=amendment)


def extract_terms(backend, contract_text: str) -> Extraction:
    """Read, check the result, and read once more with the problems listed if a check fails."""
    problems: list[str] = []
    for attempt in (1, 2):
        note = "\n\nAn earlier attempt had these problems. Fix them:\n- " + "\n- ".join(problems) if problems else ""
        try:
            terms = read_contract(backend, contract_text, note)
        except ModelError as e:
            problems = [str(e)[:300]]
            continue
        problems = structural_problems(terms, contract_text)
        if not problems:
            reasons = [f"Not found in the contract: {x}" for x in ungrounded_numbers(terms, contract_text)]
            if "AMENDMENT NO." in contract_text and terms.pricing_amendment is None:
                reasons.append("The contract has an amendment, but no pricing change was read from it")
            return Extraction(terms, attempt, reasons)
    return Extraction(None, 2, problems)
