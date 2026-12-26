"""Synthetic contracts, usage and invoices, with the right answers written to truth.json.

Two sets, made from different random seeds:
  dev   10 customers, used while writing the prompts
  test  40 customers, used only for the reported scores. About half the clause wordings
        in the test set never appear in dev, so a prompt tuned to the dev wording gets no free pass.
"""
import csv
import json
import random
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from .billing import amount_due, wrong_totals
from .terms import ContractTerms, terms_for_month

MONTHS = [date(2026, 7, 1), date(2026, 8, 1), date(2026, 9, 1)]
SYMBOL = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}
NAME_A = "Alder Beacon Cobalt Delta Ember Fern Granite Harbour Indigo Juniper Kestrel Lumen Maple Nimbus Orchid Pioneer Quartz Riverton Sable Tamarind Umber Vertex Willow Yarrow Zephyr".split()
NAME_B = "Logistics Health Retail Analytics Foods Mobility Energy Studios Finance Learning Travel Robotics".split()
SUFFIX = ["Ltd", "Inc.", "Pvt. Ltd.", "GmbH", "LLC"]
UNITS = ["API calls", "messages", "documents processed", "minutes of audio", "verification checks"]
MONTH_NAMES = "January February March April May June July August September October November December".split()


def long_date(d):
    return f"{d.day} {MONTH_NAMES[d.month - 1]} {d.year}"


def num(x):
    return f"{x:,}"


class Writer:
    """Turns pricing terms into contract wording. `seen` limits it to the wordings allowed in dev."""

    def __init__(self, rng, terms, unit, seen_only):
        self.r, self.t, self.unit, self.seen_only = rng, terms, unit, seen_only
        self.s = SYMBOL[terms.currency]
        self.unseen_used = []

    def pick(self, kind, seen, unseen):
        pool = [(x, False) for x in seen] + ([] if self.seen_only else [(x, True) for x in unseen])
        text, is_unseen = self.r.choice(pool)
        if is_unseen:
            self.unseen_used.append(kind)
        return text() if callable(text) else text

    def price(self, tier):
        shown = f"{self.s}{tier.price:,.2f}" if tier.per_units > 1 else f"{self.s}{tier.price:.4f}"
        return f"{shown} per 1,000 {self.unit}" if tier.per_units > 1 else f"{shown} per unit"

    def table(self, tiers):
        """Five ways to state the same price bands."""
        def ranges():
            out, start = [], 1
            for t in tiers:
                out.append(f"  - {num(start)} to {num(t.up_to)}: {self.price(t)}" if t.up_to else f"  - above {num(start - 1)}: {self.price(t)}")
                start = (t.up_to or 0) + 1
            return "\n".join(out)

        def widths():
            out, prev = [], 0
            for i, t in enumerate(tiers):
                if t.up_to is None:
                    out.append(f"  - all further {self.unit}: {self.price(t)}")
                else:
                    out.append(f"  - {'first' if i == 0 else 'next'} {num(t.up_to - prev)} {self.unit}: {self.price(t)}")
                    prev = t.up_to
            return "\n".join(out)

        def grid():
            out, start = ["  | From | To | Rate |", "  |---|---|---|"], 1
            for t in tiers:
                out.append(f"  | {num(start)} | {num(t.up_to) if t.up_to else 'no limit'} | {self.price(t)} |")
                start = (t.up_to or 0) + 1
            return "\n".join(out)

        def prose():
            parts = [f"{self.price(tiers[0])} up to and including {num(tiers[0].up_to)} {self.unit}"]
            for a, t in zip(tiers, tiers[1:]):
                parts.append(f"{self.price(t)} from there up to {num(t.up_to)}" if t.up_to else f"{self.price(t)} beyond {num(a.up_to)}")
            return "  " + "; ".join(parts) + "."

        def top_down():
            out = []
            for a, t in reversed(list(zip([None, *tiers], tiers))):
                if t.up_to is None:
                    out.append(f"  Over {num(a.up_to)}: {self.price(t)}")
                elif a:
                    out.append(f"  Over {num(a.up_to)} but not over {num(t.up_to)}: {self.price(t)}")
                else:
                    out.append(f"  Not over {num(t.up_to)}: {self.price(t)}")
            return "\n".join(out)

        return self.pick("bands", [ranges, widths, grid], [prose, top_down])

    def model(self):
        if self.t.pricing_model == "graduated":
            return self.pick("model", [
                "Each rate applies only to the units that fall inside its band.",
                "Bands are cumulative: moving into a higher band does not change the price of units already counted in a lower one.",
            ], [
                "Usage is priced progressively, band by band, in the manner of income tax.",
                "For the avoidance of doubt, a lower rate is never applied retroactively to units charged in an earlier band.",
            ])
        return self.pick("model", [
            "The band reached by the total for the month sets a single rate, which applies to every unit used in that month.",
            "Once monthly volume reaches a band, that band's rate applies to all units in the month, including the first.",
        ], [
            "Rates are not blended: one rate, set by the month's total volume, is applied from the first unit.",
            "On reaching a higher band, the whole of the month's usage is repriced at that band's rate.",
        ])

    def fees(self):
        lead = self.pick("lead", [
            f"The Customer shall pay for {self.unit} used in each calendar month at these rates:",
            f"Usage charges are calculated monthly on the number of {self.unit}, as follows:",
        ], [f"In consideration of the Services, {self.unit} consumed during a calendar month are chargeable thus:"])
        return f"{lead}\n{self.table(self.t.tiers)}\n{self.model()}"

    def minimum(self, amount):
        m = f"{self.s}{amount:,.2f}"
        return self.pick("minimum", [
            f"If the charges for a calendar month, after any discount, come to less than {m}, the Customer shall pay {m} for that month.",
            f"A minimum monthly commitment of {m} applies. It is compared with the charges for the month after any discount.",
        ], [
            f"The Provider will invoice the greater of (a) the month's charges net of discount and (b) {m}.",
            f"In no month shall the amount invoiced, net of discount, fall below {m}.",
        ])

    def no_minimum(self):
        return self.pick("minimum", [
            "There is no minimum commitment. The Customer pays only for what it uses.",
            "No monthly minimum applies to this Agreement.",
        ], ["The Customer gives no undertaking as to volume or spend, and none shall be implied."])

    def discount(self, pct):
        return self.pick("discount", [
            f"A discount of {pct:g}% is taken off all usage charges.",
            f"The Customer receives {pct:g}% off its usage charges each month.",
        ], [
            f"Usage charges are to be reduced by {pct:g} per cent before invoicing.",
            f"The Customer shall be invoiced {100 - pct:g}% of the usage charges calculated under the fees clause, being a reduction of {pct:g}%.",
        ])


def make_terms(r):
    count = r.choice([2, 3, 3, 4])
    base = r.choice([10_000, 20_000, 25_000, 50_000])
    limits = [base]
    for _ in range(count - 2):
        limits.append(limits[-1] * r.choice([2, 3, 4, 5]))
    limits.append(None)
    per = r.choice([1, 1000])
    price = r.choice([8, 10, 12, 15, 20, 24])
    tiers = []
    for up_to in limits:
        tiers.append({"up_to": up_to, "price": round(price if per == 1000 else price / 1000, 4), "per_units": per})
        price = round(price * r.choice([0.6, 0.7, 0.75, 0.8]), 1)
    typical = float(base * 1.5 * tiers[0]["price"] / per)
    terms = {
        "customer_name": f"{r.choice(NAME_A)} {r.choice(NAME_B)} {r.choice(SUFFIX)}",
        "currency": r.choice(list(SYMBOL)),
        "pricing_model": r.choice(["graduated", "graduated", "volume"]),
        "tiers": tiers,
        "monthly_minimum": float(round(typical * r.choice([0.3, 0.5, 0.9]), -1)) if r.random() < 0.65 else None,
        "discount_percent": r.choice([5, 7.5, 10, 12, 15]) if r.random() < 0.5 else 0,
        "pricing_amendment": None,
    }
    if r.random() < 0.45:
        change = r.choice(["rates", "one_rate", "minimum", "discount"])
        a = {"effective_date": r.choice(MONTHS[1:]).isoformat(), "tiers": None, "monthly_minimum": None, "discount_percent": None}
        if change == "rates":
            a["tiers"] = [{**t, "price": round(t["price"] * 0.85, 2 if per == 1000 else 4)} for t in tiers]
        elif change == "one_rate":
            a["tiers"] = [dict(t) for t in tiers]
            a["tiers"][0]["price"] = round(tiers[0]["price"] * 0.9, 2 if per == 1000 else 4)
        elif change == "minimum":
            a["monthly_minimum"] = float(round((terms["monthly_minimum"] or typical) * 1.4, -1))
        else:
            a["discount_percent"] = terms["discount_percent"] + 5
        terms["pricing_amendment"] = a
        terms["_change"] = change
    return terms


def write_contract(r, raw, unit, seen_only):
    change = raw.pop("_change", None)
    terms = ContractTerms.model_validate(raw)
    w = Writer(r, terms, unit, seen_only)
    s = w.s
    clauses = [
        ("services", "Services", f"The Provider gives the Customer access to its hosted platform. Usage is measured in {unit}."),
        ("fees", "Fees", w.fees()),
        ("metering", "Metering", "Usage is taken from the Provider's event records. Each event carries a unique identifier and is charged once, even if it is recorded more than once."),
    ]
    if terms.monthly_minimum:
        clauses.append(("minimum", "Minimum commitment", w.minimum(terms.monthly_minimum)))
    elif r.random() < 0.5:
        clauses.append(("minimum", "Commitment", w.no_minimum()))
    if terms.discount_percent:
        clauses.append(("discount", "Discount", w.discount(terms.discount_percent)))
    # Clauses full of numbers that are not pricing terms: the extraction has to leave them alone.
    clauses += [
        ("payment", "Payment", f"Invoices are due within {r.choice([15, 30, 45, 60])} days. " + r.choice(["", f"An early settlement rebate of {r.choice([1, 2])}% is credited separately if payment arrives within 7 days; it does not change the invoice."])),
        ("late", "Late payment", f"Overdue amounts bear interest at {r.choice([1, 1.5, 2])}% per month."),
        ("service_levels", "Service levels", f"The Provider targets {r.choice([99.5, 99.9])}% availability. If it is missed, the Customer may claim a service credit of {r.choice([5, 10])}% of that month's charges by separate credit note."),
        ("liability", "Liability", f"Each party's total liability is limited to {s}{r.choice([50_000, 100_000, 250_000]):,}."),
        ("term", "Term and renewal", f"This Agreement starts on 1 July 2026 and runs for {r.choice([12, 24, 36])} months. On renewal the Provider may raise rates by up to {r.choice([3, 5, 8])}%."),
        ("termination", "Termination", f"Either party may end this Agreement on {r.choice([30, 60, 90])} days' written notice."),
    ]
    head, tail = clauses[:1], clauses[1:]
    r.shuffle(tail)
    lines = ["MASTER SERVICES AGREEMENT", "", f"Between Northwind Metering Ltd (the Provider) and {terms.customer_name} (the Customer).", ""]
    ids = {}
    for i, (key, title, body) in enumerate(head + tail, 1):
        ids[key] = str(i)
        lines += [f"{i}. {title}", body, ""]

    a = terms.pricing_amendment
    if a or r.random() < 0.3:
        eff = a.effective_date if a else r.choice(MONTHS[1:])
        lines += ["AMENDMENT NO. 1", "", f"A1. Effective date", f"This Amendment takes effect on {long_date(eff)}. Usage before that date is charged on the original terms.", ""]
        if change == "rates":
            title, body = "Revised rates", f"The rates in clause {ids['fees']} are replaced by:\n{w.table(a.tiers)}\nThe method of applying the bands does not change."
        elif change == "one_rate":
            title, body = "Revised rate", f"In clause {ids['fees']}, the rate for the lowest band is changed from {w.price(terms.tiers[0])} to {w.price(a.tiers[0])}. The other bands keep their rates."
        elif change == "minimum":
            title, body = "Minimum commitment", w.minimum(a.monthly_minimum) + " This replaces any earlier minimum."
        elif change == "discount":
            title, body = "Discount", w.discount(a.discount_percent) + " This replaces any earlier discount."
        else:
            title, body = "Notices", "Notices to the Customer shall be sent to its finance department at its registered office."
        ids["amendment"] = "A2" if a else None
        lines += [f"A2. {title}", body, "", "A3. Other terms", "All other terms of the Agreement stay in force.", ""]
    return terms, "\n".join(lines), ids, w.unseen_used


def governing_clause(cause, terms, month, ids, change):
    """The clause that proves the mistake."""
    if cause == "duplicate_usage":
        return ids["metering"]
    if cause == "amendment_ignored":
        return ids["amendment"]
    amended = terms.pricing_amendment and month >= terms.pricing_amendment.effective_date
    kind = {"first_band_rate_for_all": "fees", "minimum_not_applied": "minimum", "discount_missed": "discount"}[cause]
    amended_kind = {"rates": "fees", "one_rate": "fees", "minimum": "minimum", "discount": "discount"}.get(change)
    return ids["amendment"] if amended and amended_kind == kind else ids[kind]


def generate(out: Path, customers: int, seed: int, seen_only: bool, error_rate=0.4):
    r = random.Random(seed)
    (out / "contracts").mkdir(parents=True, exist_ok=True)
    usage, invoices, truth, names = [], [], {"contracts": {}, "invoices": {}}, set()
    event, planted = 0, Counter()
    for c in range(1, customers + 1):
        cid = f"C{c:03d}"
        raw = make_terms(r)
        while raw["customer_name"] in names:
            raw = make_terms(r)
        names.add(raw["customer_name"])
        change = raw.get("_change")
        terms, text, ids, unseen = write_contract(r, raw, r.choice(UNITS), seen_only)
        (out / "contracts" / f"{cid}.txt").write_text(text)
        truth["contracts"][cid] = {"terms": terms.model_dump(mode="json"), "clauses": ids, "unseen_wording": unseen, "change": change}

        base = terms.tiers[0].up_to
        for m in MONTHS:
            target = int(base * r.choice([0.4, 0.8, 1.6, 2.5, 4]))
            n = r.randint(40, 60)
            weights = [r.random() + 0.2 for _ in range(n)]
            sizes = [max(1, int(target * x / sum(weights))) for x in weights]
            rows = []
            for size in sizes:
                event += 1
                rows.append((f"E{event:06d}", cid, (m + timedelta(days=r.randrange(28))).isoformat(), size))
            repeats = r.sample(rows, r.randint(2, 5)) if r.random() < 0.5 else []
            usage += rows + repeats
            units, raw_units = sum(sizes), sum(sizes) + sum(x[3] for x in repeats)

            right = amount_due(units, terms_for_month(terms, m))
            total, cause = right, "none"
            amended = terms_for_month(terms, m).amended
            if r.random() < (error_rate * 1.5 if amended else error_rate):
                wrong = wrong_totals(terms, m, units, raw_units)
                # Keep only mistakes that change the bill and can be told apart from each other.
                usable = [k for k, v in wrong.items() if abs(v - right) >= Decimal(1) and list(wrong.values()).count(v) == 1]
                if usable:
                    # Use the mistake seen least so far, so that no type is left with a handful of cases.
                    cause = min(usable, key=lambda k: (planted[k], r.random()))
                    planted[cause] += 1
                    total = wrong[cause]
            inv = f"INV-{cid[1:]}-{m:%m}"
            invoices.append((inv, cid, m.isoformat(), terms.currency, total))
            truth["invoices"][inv] = {
                "customer_id": cid, "billed": str(total), "expected": str(right), "cause": cause,
                "clause": None if cause == "none" else governing_clause(cause, terms, m, ids, change),
            }
    r.shuffle(usage)
    for name, header, rows in [
        ("usage", ["event_id", "customer_id", "event_date", "units"], usage),
        ("invoices", ["invoice_id", "customer_id", "month", "currency", "total"], invoices),
    ]:
        with (out / f"{name}.csv").open("w", newline="") as f:
            csv.writer(f).writerows([header, *rows])
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    return truth


def main(root=Path("data")):
    for name, n, seed, seen in [("dev", 10, 7, True), ("test", 40, 2026, False)]:
        t = generate(root / name, n, seed, seen)
        wrong = sum(i["cause"] != "none" for i in t["invoices"].values())
        print(f"{name}: {n} contracts, {len(t['invoices'])} invoices, {wrong} with a planted error")


if __name__ == "__main__":
    main()
