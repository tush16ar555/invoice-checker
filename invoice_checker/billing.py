"""Billing rules. Plain Python and SQL: the language model never does the arithmetic."""
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import duckdb

from .terms import ContractTerms, EffectiveTerms, terms_for_month

CENT = Decimal("0.01")

CAUSES = {
    "none": "The invoice matches the contract.",
    "duplicate_usage": "Repeated usage events were billed more than once.",
    "first_band_rate_for_all": "Every unit was charged at the first band's rate.",
    "minimum_not_applied": "The monthly minimum was not charged.",
    "discount_missed": "The contract discount was not taken off.",
    "amendment_ignored": "The pricing from before the amendment was used.",
    "unknown": "The total is wrong, but it does not match any known mistake.",
}

# What to look for in the contract when explaining each mistake.
BROKEN_RULE = {
    "duplicate_usage": "an event recorded more than once is charged only once",
    "first_band_rate_for_all": "the rates for each usage band",
    "minimum_not_applied": "the minimum charge for a month",
    "discount_missed": "the discount on usage charges",
    "amendment_ignored": "what the amendment changes: new rates, minimum or discount",
}


def money(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def usage_charge(quantity: int, terms: EffectiveTerms) -> Decimal:
    if terms.pricing_model == "volume":
        for t in terms.tiers:
            if t.up_to is None or quantity <= t.up_to:
                return quantity * t.unit_price
    total, start = Decimal(0), 0
    for t in terms.tiers:
        end = quantity if t.up_to is None else min(quantity, t.up_to)
        total += max(0, end - start) * t.unit_price
        start = max(start, end)
    return total


def amount_due(quantity: int, terms: EffectiveTerms, *, skip_minimum=False, skip_discount=False, first_band_only=False) -> Decimal:
    if first_band_only:
        charge = quantity * terms.tiers[0].unit_price
    else:
        charge = usage_charge(quantity, terms)
    if not skip_discount:
        charge *= 1 - terms.discount_percent / 100
    if not skip_minimum:
        charge = max(charge, terms.monthly_minimum)
    return money(charge)


@dataclass
class CheckResult:
    invoice_id: str
    customer_id: str
    month: date
    currency: str
    metered_units: int
    raw_units: int
    billed: Decimal
    expected: Decimal
    cause: str
    amendment_in_effect: bool

    @property
    def difference(self) -> Decimal:
        return self.billed - self.expected

    @property
    def status(self) -> str:
        if self.difference == 0:
            return "correct"
        return "overbilled" if self.difference > 0 else "underbilled"


def wrong_totals(terms: ContractTerms, month: date, units: int, raw_units: int) -> dict[str, Decimal]:
    """The total each known mistake would have produced, so a wrong invoice can be matched to its cause."""
    now = terms_for_month(terms, month)
    totals = {
        "duplicate_usage": amount_due(raw_units, now),
        "first_band_rate_for_all": amount_due(units, now, first_band_only=True),
        "minimum_not_applied": amount_due(units, now, skip_minimum=True),
        "discount_missed": amount_due(units, now, skip_discount=True),
    }
    if now.amended:
        totals["amendment_ignored"] = amount_due(units, terms_for_month(terms, month, ignore_amendment=True))
    return totals


class Billing:
    """Usage and invoices, loaded from CSV into an in-memory DuckDB."""

    def __init__(self, data_dir: Path):
        self.db = duckdb.connect()
        for name in ("usage", "invoices"):
            self.db.execute(f"CREATE TABLE {name} AS SELECT * FROM read_csv('{data_dir / name}.csv', header=true)")
        # A repeated event_id is the same event delivered twice, so it counts once.
        self.db.execute("""
            CREATE VIEW monthly_usage AS
            WITH unique_events AS (
                SELECT event_id, any_value(customer_id) AS customer_id,
                       any_value(event_date) AS event_date, any_value(units) AS units
                FROM usage GROUP BY event_id
            ), clean AS (
                SELECT customer_id, date_trunc('month', event_date)::DATE AS month, sum(units)::BIGINT AS units
                FROM unique_events GROUP BY ALL
            ), raw AS (
                SELECT customer_id, date_trunc('month', event_date)::DATE AS month, sum(units)::BIGINT AS raw_units
                FROM usage GROUP BY ALL
            )
            SELECT * FROM clean JOIN raw USING (customer_id, month)
        """)

    def invoices(self, customer_id: str | None = None) -> list[str]:
        rows = self.db.cursor().execute(
            "SELECT invoice_id FROM invoices WHERE $1 IS NULL OR customer_id = $1 ORDER BY invoice_id", [customer_id]
        ).fetchall()
        return [r[0] for r in rows]

    def invoice(self, invoice_id: str):
        # A cursor per call: DuckDB refuses to share one connection between threads.
        row = self.db.cursor().execute("""
            SELECT customer_id, month, currency, total::VARCHAR, coalesce(units, 0), coalesce(raw_units, 0)
            FROM invoices LEFT JOIN monthly_usage USING (customer_id, month) WHERE invoice_id = ?
        """, [invoice_id]).fetchone()
        if row is None:
            raise KeyError(f"No invoice {invoice_id}")
        return row

    def check(self, invoice_id: str, terms: ContractTerms) -> CheckResult:
        customer_id, month, currency, total, units, raw_units = self.invoice(invoice_id)
        billed = money(Decimal(total))
        now = terms_for_month(terms, month)
        expected = amount_due(units, now)
        cause = "none"
        if billed != expected:
            matches = [c for c, t in wrong_totals(terms, month, units, raw_units).items() if t == billed]
            cause = matches[0] if matches else "unknown"
        return CheckResult(invoice_id, customer_id, month, currency, units, raw_units, billed, expected, cause, now.amended)
