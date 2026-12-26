"""Expected amounts here were worked out by hand, not by the billing code, so they can catch a bug in it."""
from datetime import date
from decimal import Decimal

import pytest

from invoice_checker.billing import Billing, amount_due
from invoice_checker.terms import ContractTerms, structural_problems, terms_for_month, ungrounded_numbers

AUG, SEP = date(2026, 8, 1), date(2026, 9, 1)


def contract(**changes):
    base = dict(customer_name="Acme", currency="USD", pricing_model="graduated",
                tiers=[dict(up_to=1000, price=10, per_units=1000), dict(up_to=5000, price=8, per_units=1000), dict(up_to=None, price=5, per_units=1000)],
                monthly_minimum=None, discount_percent=0, pricing_amendment=None)
    return ContractTerms.model_validate({**base, **changes})


@pytest.mark.parametrize("units, graduated, volume", [
    (0, "0.00", "0.00"),
    (1000, "10.00", "10.00"),      # last unit of band 1
    (1001, "10.01", "8.01"),       # 10 + 0.008; 1001 x 0.008 = 8.008
    (5000, "42.00", "40.00"),      # 10 + 4000 x 0.008; 5000 x 0.008
    (7000, "52.00", "35.00"),      # 10 + 32 + 2000 x 0.005; 7000 x 0.005
])
def test_bands(units, graduated, volume):
    assert amount_due(units, terms_for_month(contract(), AUG)) == Decimal(graduated)
    assert amount_due(units, terms_for_month(contract(pricing_model="volume"), AUG)) == Decimal(volume)


def test_discount_comes_before_minimum():
    # 52.00 less 10% is 46.80, which is under the 50.00 minimum.
    assert amount_due(7000, terms_for_month(contract(monthly_minimum=50, discount_percent=10), AUG)) == Decimal("50.00")
    assert amount_due(7000, terms_for_month(contract(monthly_minimum=40, discount_percent=10), AUG)) == Decimal("46.80")


def test_amendment_starts_on_its_date_and_keeps_what_it_does_not_change():
    c = contract(discount_percent=10, pricing_amendment=dict(effective_date="2026-09-01", tiers=None, monthly_minimum=60, discount_percent=None))
    assert amount_due(7000, terms_for_month(c, AUG)) == Decimal("46.80")
    assert amount_due(7000, terms_for_month(c, SEP)) == Decimal("60.00")
    assert terms_for_month(c, SEP).discount_percent == 10


@pytest.fixture
def billing(tmp_path):
    # C1 used 7,000 units; the 2,000-unit event was recorded twice.
    (tmp_path / "usage.csv").write_text("event_id,customer_id,event_date,units\nE1,C1,2026-08-01,5000\nE2,C1,2026-08-31,2000\nE2,C1,2026-08-31,2000\n")
    def make(total):
        (tmp_path / "invoices.csv").write_text(f"invoice_id,customer_id,month,currency,total\nI1,C1,2026-08-01,USD,{total}\n")
        return Billing(tmp_path)
    return make


@pytest.mark.parametrize("total, status, cause", [
    ("52.00", "correct", "none"),
    ("62.00", "overbilled", "duplicate_usage"),          # 9,000 units: 10 + 32 + 20
    ("70.00", "overbilled", "first_band_rate_for_all"),  # 7,000 x 0.010
    ("51.00", "underbilled", "unknown"),
])
def test_check_names_the_mistake(billing, total, status, cause):
    r = billing(total).check("I1", contract())
    assert (r.metered_units, r.expected, r.status, r.cause) == (7000, Decimal("52.00"), status, cause)


def test_bad_extractions_are_caught():
    c = contract(tiers=[dict(up_to=1000, price=10, per_units=1000), dict(up_to=1000, price=8, per_units=1000), dict(up_to=3000, price=5, per_units=1000)],
                 pricing_amendment=dict(effective_date="1801-08-01", tiers=None, monthly_minimum=5, discount_percent=None))
    text = " ".join(structural_problems(c, "in 2026"))
    assert "last band" in text and "must rise" in text and "1801" in text
    assert structural_problems(contract(), "") == []


def test_numbers_missing_from_the_contract_are_reported():
    assert ungrounded_numbers(contract(), "1,000 units at $10.00, 5,000 at $8.00") == ["price 5"]


def test_checks_can_run_at_the_same_time(billing):
    from concurrent.futures import ThreadPoolExecutor
    b = billing("52.00")
    with ThreadPoolExecutor(8) as pool:
        assert {r.cause for r in pool.map(lambda _: b.check("I1", contract()), range(200))} == {"none"}
