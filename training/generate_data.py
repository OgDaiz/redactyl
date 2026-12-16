"""Generate a synthetic, license-clean NER dataset for the redactyl model.

Every example is produced from templates filled with Faker values and the
vocab lists in ./vocab, so the dataset can be redistributed under Apache-2.0
with no third-party data terms attached.

Labels: PERSON, ADDRESS, MEDICAL_CONDITION, MEDICATION.
(Emails, phones, keys, IDs... are caught by rules, so here they appear as
unlabeled context: the model learns they are *not* names.)

Generalisation is measured honestly: names, conditions and medications are
split so the test set uses values the model never saw in training.

    python training/generate_data.py --out data --train 20000 --test 2000
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from faker import Faker

HERE = Path(__file__).parent
SLOT = re.compile(r"\{(\w+)\}")
LABELED = {"P": "PERSON", "F": "PERSON", "L": "PERSON", "P2": "PERSON", "A": "ADDRESS",
           "C": "MEDICAL_CONDITION", "C2": "MEDICAL_CONDITION", "M": "MEDICATION", "M2": "MEDICATION"}

# --------------------------------------------------------------------------- #
# templates (one per line; {X} slots). Deliberately mixed: chat prompts,
# emails, clinical notes, tickets, code, JSON, CSV, casual lowercase text.
# --------------------------------------------------------------------------- #
TEMPLATES = r"""
My name is {P} and I need help writing a cover letter.
Hi, I'm {F}. Can you summarize this contract for me?
Please draft an email to {P} telling them the meeting moved to {DAY}.
Write a polite reminder to {F} {L} about the unpaid invoice of ${NUM}.
{P} lives at {A} and wants to change her delivery address.
Ship the package to {P}, {A}.
Can you translate this letter for my grandmother {P}? She lives at {A}.
Customer {P} ({EMAIL}) reported that the app crashes on login.
Ticket #{NUM}: {P} says they were double charged. Phone: {PHONE}.
Summarize: {P} was diagnosed with {C} in {YEAR} and is currently taking {M}.
Patient: {P}. Dx: {C}. Rx: {M} 500mg twice daily.
Pt {L} presents with worsening {C}; started on {M}, follow up in 2 weeks.
{P}, 54, history of {C} and {C2}, meds include {M} and {M2}.
My son {F} has {C}. Is it safe for him to take {M} with ibuprofen?
I was just diagnosed with {C} and my doctor prescribed {M}. What side effects should I expect?
Can {M} cause weight gain? I've been on it for {C} for two years.
Explain {C} in simple terms for my mum.
Rewrite this discharge note: "{P} admitted for {C}, discharged on {M}. Address on file: {A}."
Dr. {L} recommended I stop taking {M} because of my {C}.
Referral letter for {P} regarding suspected {C}.
hey can u remind {F} to pick up her {M} from the pharmacy
my girlfriend {F} has {C} and i dont know how to support her
lol {F} just told me {P2} is moving to {A}
tell {F} i said thanks for the help with the {ORG} report
{P} and {P2} are co-founders of {ORG}. Write a bio for both.
Draft a recommendation letter for {P}, who worked with me at {ORG} for three years.
Rate this resume: {P}, {EMAIL}, {PHONE}, {A}. Experience: Senior Engineer at {ORG}.
Our landlord {P} at {A} hasn't fixed the heating.
The deed lists {P} as owner of the property at {A}.
Send flowers to {A} for {F}'s birthday.
Book a taxi from {A} to the {CITY} airport for {P}.
Meeting notes: {F} will handle the {ORG} migration; {P2} owns QA.
@{F} can you review the PR before {DAY}?
Thanks {F}! Talk soon.
Dear {P},\nThank you for your application to {ORG}.\nBest regards,\n{P2}
From: {P} <{EMAIL}>\nSubject: Follow up\n\nHi {F2}, just checking in on the proposal.
# TODO({F}): remove this hack before release\ndef handler(event):\n    return None
// author: {P}\nconst api = createClient(config);
{"name": "{P}", "address": "{A}", "email": "{EMAIL}", "plan": "pro"}
{"patient": "{P}", "diagnosis": "{C}", "medication": "{M}", "visit": "{DATE}"}
name,address,condition\n{P},"{A}",{C}
INSERT INTO users (name, address) VALUES ('{P}', '{A}');
user = User(name="{P}", city="{CITY}")
Emergency contact: {P2} ({PHONE}), relationship: sister.
The witness, {P}, stated she saw the car outside {A} at around 9pm.
In the case of {L} v. {ORG}, the court found for the plaintiff.
{P} has been prescribed {M} for {C}; please check interactions with {M2}.
Mental health check-in: {F} reports {C} symptoms are improving with {M}.
I'm {F}, 29, recently found out I have {C}. Any diet tips?
Translate to French: "My husband {F} is allergic to {M}."
Write a sympathy card for {P}, whose father passed away from {C}.
Can you help {P} fill out the insurance claim for her {C} treatment?
Lab results for {P}: HbA1c 8.1%, consistent with poorly controlled {C}.
Continue {M}. Add {M2} 10mg at night. Review {C} in 3 months. Signed, Dr {P}.
{P} ({AGE}) attends with partner {P2}; known {C}.
Please call {F} back at {PHONE} about the delivery to {A}.
Who is responsible for the {ORG} account? I think it's {P}.
Rent agreement between {P} (tenant) and {P2} (landlord) for {A}.
Give me feedback on this story: {F} walked down {STREET} thinking about her {C}.
our new hire {P} starts {DAY}, please set up their laptop
Remind me to call {F} about her {M} refill.
Could you check whether {M} interacts with {M2}? Asking for my dad {F}.
Generate a SOAP note. S: {P} c/o fatigue. A: likely {C}. P: start {M}.
{P}'s shipping label: {A}.
Billing address: {A}
Deliver to: {P}, {A}
Applicant: {P}; Current address: {A}; Previous address: {A2}
Hello {F}, your order #{NUM} has shipped.
CEO {P} announced that {ORG} will open an office in {CITY}.
Hey {F}, are we still on for {DAY}?
""".strip().splitlines()

# Negative / hard-negative templates: capitalised words that are NOT names,
# health words used generically, cities alone, etc. Nothing labeled.
NEGATIVES = r"""
The {ORG} quarterly report is due on {DAY}.
Apple released a new iPhone and Amazon cut prices on Prime Day.
I moved to {CITY} last year and love the food.
What is the capital of {COUNTRY}?
Explain how Python decorators work with an example.
Write a SQL query that joins orders and customers by customer_id.
The weather in {CITY} is great in {MONTH}.
Our team uses Jira, Slack and GitHub Actions.
How many calories are in a banana?
What are the symptoms of a common cold?
Write a haiku about the ocean.
Summarize the plot of Romeo and Juliet.
The Lincoln Memorial and the Jefferson Memorial are in Washington.
Mercedes and Jaguar both released electric models.
Victoria station was closed on {DAY} due to strikes.
Use the Washington method to calculate the score.
Our Grace period is 30 days after the due date.
{ORG} reported revenue of ${NUM} million.
The Health Insurance Portability and Accountability Act is often called HIPAA.
Our product roadmap for {MONTH} includes dark mode and offline sync.
Main Street businesses saw an increase in foot traffic.
Debug this: TypeError: Cannot read properties of undefined (reading 'map')
Turn on Do Not Disturb from Settings > Focus.
The meeting is in Conference Room B on the third floor.
What does the Parkinson law say about work and time?
I need a recipe for jollof rice for 10 people.
""".strip().splitlines()

NG_FIRST = ("Adebayo Chinedu Ngozi Oluwaseun Emeka Funmilayo Tunde Aisha Ifeoma Babajide Chiamaka Yetunde "
            "Obinna Kelechi Bukola Musa Halima Ibrahim Zainab Uchenna Folake Segun Amaka Damilola Tobi "
            "Kofi Ama Kwame Akosua Wanjiru Njeri Otieno Achieng Thabo Lerato Sipho Nomvula Abebe Tsion").split()
NG_LAST = ("Okafor Adeyemi Balogun Okonkwo Eze Nwosu Ogunleye Bello Abubakar Danjuma Adewale Chukwu "
           "Olawale Obi Afolabi Igwe Ojo Lawal Mensah Owusu Boateng Kamau Mwangi Ochieng Ndlovu Dlamini "
           "Mokoena Tesfaye Bekele Haile").split()
NG_STREETS = ("Allen Avenue|Adeola Odeku Street|Awolowo Road|Admiralty Way|Herbert Macaulay Way|Ozumba Mbadiwe "
              "Avenue|Aminu Kano Crescent|Ahmadu Bello Way|Opebi Road|Bode Thomas Street").split("|")
NG_AREAS = "Ikeja|Victoria Island|Lekki Phase 1|Yaba|Surulere|Wuse 2|Garki|Maitama|Ikoyi|GRA Port Harcourt".split("|")
NG_CITIES = "Lagos|Abuja|Port Harcourt|Ibadan|Kano|Enugu".split("|")

LOCALES = ["en_US", "en_GB", "en_IN", "en_CA", "en_AU", "es_ES", "es_MX", "fr_FR", "de_DE", "it_IT", "pt_BR", "nl_NL", "pl_PL", "tr_TR"]


def load_vocab(name: str) -> list[str]:
    return [l.strip() for l in (HERE / "vocab" / name).read_text(encoding="utf-8").splitlines() if l.strip()]


class Filler:
    def __init__(self, rng: random.Random, conditions: list[str], meds: list[str], name_pool: dict | None):
        self.rng = rng
        self.fakers = {loc: Faker(loc) for loc in LOCALES}
        for f in self.fakers.values():
            f.seed_instance(rng.randint(0, 2**31))
        self.conditions, self.meds = conditions, meds
        self.name_pool = name_pool  # used to keep train/test names disjoint
        self.ctx: dict[str, str] = {}

    @property
    def fk(self) -> Faker:
        return self.fakers[self.rng.choice(LOCALES)]

    def person(self) -> tuple[str, str]:
        r = self.rng.random()
        if r < 0.2:
            first, last = self.rng.choice(NG_FIRST), self.rng.choice(NG_LAST)
        else:
            fk = self.fk
            first, last = fk.first_name(), fk.last_name()
        if self.name_pool is not None:
            first = self.name_pool["first"](first)
            last = self.name_pool["last"](last)
        return first, last

    def address(self) -> str:
        r = self.rng.random()
        if r < 0.2:
            s = f"{self.rng.randint(1, 250)} {self.rng.choice(NG_STREETS)}, {self.rng.choice(NG_AREAS)}"
            return s + (f", {self.rng.choice(NG_CITIES)}" if self.rng.random() < 0.5 else "")
        fk = self.fakers[self.rng.choice(["en_US", "en_GB", "en_CA", "en_AU", "de_DE", "fr_FR"])]
        if r < 0.55:
            return fk.street_address()
        return fk.address().replace("\n", ", ")

    def fill(self, template: str) -> tuple[str, list[tuple[int, int, str]]]:
        first, last = self.person()
        first2, last2 = self.person()
        full = f"{first} {last}"
        if self.rng.random() < 0.1:
            mid = self.person()[0]
            full = f"{first} {mid} {last}"
        values = {
            "P": full, "F": first, "L": last, "P2": f"{first2} {last2}", "F2": first2,
            "A": self.address(), "A2": self.address(),
            "C": self.rng.choice(self.conditions), "C2": self.rng.choice(self.conditions),
            "M": self.rng.choice(self.meds), "M2": self.rng.choice(self.meds),
            "EMAIL": self.fk.email(), "PHONE": self.fk.phone_number(), "ORG": self.fk.company(),
            "CITY": self.rng.choice([self.fk.city(), *NG_CITIES]), "COUNTRY": self.fk.country(),
            "DAY": self.rng.choice("Monday Tuesday Wednesday Thursday Friday Saturday Sunday tomorrow".split()),
            "MONTH": self.fk.month_name(), "YEAR": str(self.rng.randint(1995, 2025)),
            "DATE": self.fk.date(), "NUM": str(self.rng.randint(10, 99999)), "AGE": str(self.rng.randint(18, 90)),
            "STREET": self.fk.street_name(),
        }
        out, spans, pos = [], [], 0
        for m in SLOT.finditer(template):
            out.append(template[pos : m.start()])
            cur = sum(len(x) for x in out)
            key = m.group(1)
            val = values[key]
            if key in ("C", "C2", "M", "M2") and self.rng.random() < 0.15:
                val = val.capitalize() if val[0].islower() else val
            out.append(val)
            if key in LABELED:
                spans.append((cur, cur + len(val), LABELED[key]))
            pos = m.end()
        out.append(template[pos:])
        text = "".join(out).replace("\\n", "\n")
        # .replace may shift offsets if a literal \n precedes a span: recompute
        if "\\n" in template:
            text, spans = self._fix_newlines("".join(out), spans)
        if self.rng.random() < 0.12:  # casual all-lowercase writing
            text = text.lower()
        return text, spans

    @staticmethod
    def _fix_newlines(raw: str, spans):
        fixed = []
        for s, e, lab in spans:
            ds = raw[:s].count("\\n")
            de = raw[:e].count("\\n")
            fixed.append((s - ds, e - de, lab))
        return raw.replace("\\n", "\n"), fixed


def split_vocab(items: list[str], rng: random.Random, frac: float) -> tuple[list[str], list[str]]:
    items = items[:]
    rng.shuffle(items)
    k = max(1, int(len(items) * frac))
    return items[k:], items[:k]


def make_name_pool(rng: random.Random, is_test: bool, frac: float):
    """Deterministically assign each name to train or test by hash; remap if wrong side."""
    import hashlib

    def side(name: str) -> bool:
        return int(hashlib.md5(name.encode()).hexdigest(), 16) % 1000 < frac * 1000

    fakers = [Faker(loc) for loc in LOCALES]
    for f in fakers:
        f.seed_instance(rng.randint(0, 2**31))

    def picker(kind: str):
        pool_ng = NG_FIRST if kind == "first" else NG_LAST

        def pick(name: str) -> str:
            for _ in range(30):
                if side(name) == is_test:
                    return name
                fk = rng.choice(fakers)
                name = rng.choice(pool_ng) if rng.random() < 0.2 else (fk.first_name() if kind == "first" else fk.last_name())
            return name
        return pick

    return {"first": picker("first"), "last": picker("last")}


def generate(n: int, rng: random.Random, conditions, meds, name_pool, neg_rate: float = 0.12):
    filler = Filler(rng, conditions, meds, name_pool)
    for _ in range(n):
        tpl = rng.choice(NEGATIVES) if rng.random() < neg_rate else rng.choice(TEMPLATES)
        text, spans = filler.fill(tpl)
        if tpl in NEGATIVES:
            spans = []
        yield {"text": text, "spans": [{"start": s, "end": e, "label": l} for s, e, l in spans]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--holdout", type=float, default=0.2, help="fraction of vocab/names reserved for test")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    cond_tr, cond_te = split_vocab(load_vocab("conditions.txt"), rng, a.holdout)
    med_tr, med_te = split_vocab(load_vocab("medications.txt"), rng, a.holdout)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, n, conds, meds, is_test in (("train", a.train, cond_tr, med_tr, False), ("test", a.test, cond_te, med_te, True)):
        pool = make_name_pool(random.Random(a.seed + is_test), is_test, a.holdout)
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for ex in generate(n, random.Random(a.seed * 7 + is_test), conds, meds, pool):
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"wrote {n} examples to {out / f'{split}.jsonl'}")


if __name__ == "__main__":
    main()
