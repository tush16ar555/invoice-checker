"""The shape of a contract's pricing terms, and the checks an extraction must pass."""
import re
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field


class Tier(BaseModel):
    up_to: int | None = Field(description="Last unit covered by this band, counted from the start of the month. null for the final, unlimited band.")
    price: float = Field(description="Price exactly as written in the contract, without converting it.")
    per_units: int = Field(description="How many units that price buys: 1 if the price is per unit, 1000 if it is per 1,000 units.")

    @property
    def unit_price(self) -> Decimal:
        # str() first: Decimal(0.1) would carry the float's rounding error into the bill.
        return Decimal(str(self.price)) / Decimal(self.per_units)


class PricingAmendment(BaseModel):
    """Changes to the original terms. None means that item did not change."""
    effective_date: date
    tiers: list[Tier] | None
    monthly_minimum: float | None
    discount_percent: float | None


class ContractTerms(BaseModel):
    customer_name: str
    currency: Literal["USD", "EUR", "GBP", "INR"]
    pricing_model: Literal["graduated", "volume"]
    tiers: list[Tier]
    monthly_minimum: float | None
    discount_percent: float
    pricing_amendment: PricingAmendment | None


class EffectiveTerms(BaseModel):
    """What applies in one month, after any amendment is taken into account."""
    pricing_model: str
    tiers: list[Tier]
    monthly_minimum: Decimal
    discount_percent: Decimal
    amended: bool = False


def terms_for_month(terms: ContractTerms, month: date, ignore_amendment: bool = False) -> EffectiveTerms:
    a = terms.pricing_amendment
    use = a is not None and month >= a.effective_date and not ignore_amendment

    def pick(name):
        new = getattr(a, name) if use else None
        return new if new is not None else getattr(terms, name)

    return EffectiveTerms(
        pricing_model=terms.pricing_model,
        tiers=pick("tiers"),
        monthly_minimum=Decimal(str(pick("monthly_minimum") or 0)),
        discount_percent=Decimal(str(pick("discount_percent") or 0)),
        amended=use,
    )


def structural_problems(terms: ContractTerms, contract_text: str) -> list[str]:
    """Rules any real price table obeys. A failure here is sent back to the model once."""
    problems = []
    a = terms.pricing_amendment
    if a and str(a.effective_date.year) not in contract_text:
        problems.append(f"pricing_amendment.effective_date: the year {a.effective_date.year} is not in the contract")
    tables = [("tiers", terms.tiers)]
    if terms.pricing_amendment and terms.pricing_amendment.tiers is not None:
        tables.append(("pricing_amendment.tiers", terms.pricing_amendment.tiers))
    for name, tiers in tables:
        if not tiers:
            problems.append(f"{name} is empty")
            continue
        limits = [t.up_to for t in tiers]
        if limits[-1] is not None:
            problems.append(f"{name}: the last band must have up_to = null")
        if any(x is None for x in limits[:-1]):
            problems.append(f"{name}: only the last band may have up_to = null")
        else:
            finite = limits[:-1]
            if any(b <= a for a, b in zip(finite, finite[1:])):
                problems.append(f"{name}: up_to must rise from band to band and count from the start of the month")
        if any(t.price <= 0 or t.per_units <= 0 for t in tiers):
            problems.append(f"{name}: price and per_units must be above zero")
    discounts = [terms.discount_percent]
    if terms.pricing_amendment and terms.pricing_amendment.discount_percent is not None:
        discounts.append(terms.pricing_amendment.discount_percent)
    if any(not 0 <= d < 100 for d in discounts):
        problems.append("discount_percent must be between 0 and 100")
    return problems


def ungrounded_numbers(terms: ContractTerms, contract_text: str) -> list[str]:
    """Extracted figures that never appear in the contract. They may be sums, or invented: a person should look."""
    in_text = {Decimal(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", contract_text)}
    tables = [terms]
    if terms.pricing_amendment:
        tables.append(terms.pricing_amendment)
    found = []
    for t in tables:
        previous = 0
        for tier in t.tiers or []:
            found.append(("price", tier.price))
            # A limit may be stated directly or as the size of the band ("next 30,000").
            if tier.up_to and Decimal(tier.up_to - previous) not in in_text:
                found.append(("band limit", tier.up_to))
            previous = tier.up_to or 0
        found += [("minimum", t.monthly_minimum), ("discount", t.discount_percent)]
    return sorted({f"{label} {value:g}" if isinstance(value, float) else f"{label} {value}"
                   for label, value in found if value and Decimal(str(value)) not in in_text})
