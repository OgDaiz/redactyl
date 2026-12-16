"""Deterministic detectors: regexes backed by checksums and context words.

Rules handle anything with a fixed shape (emails, card numbers, API keys).
They are fast, explainable and have no false negatives on well-formed input,
so the model only has to learn what needs context (names, addresses, health).
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable

from ..entities import Entity, Span

# --------------------------------------------------------------------------- #
# validators
# --------------------------------------------------------------------------- #


def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def iban_ok(raw: str) -> bool:
    s = raw.replace(" ", "").upper()
    if not 15 <= len(s) <= 34:
        return False
    rearranged = s[4:] + s[:4]
    try:
        num = "".join(str(int(c, 36)) for c in rearranged)
    except ValueError:
        return False
    return int(num) % 97 == 1


def nhs_ok(raw: str) -> bool:
    d = re.sub(r"\D", "", raw)
    if len(d) != 10:
        return False
    total = sum(int(c) * w for c, w in zip(d[:9], range(10, 1, -1)))
    check = 11 - total % 11
    if check == 11:
        check = 0
    return check != 10 and check == int(d[9])


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


_PLACEHOLDER_VALUES = re.compile(
    r"""^(?:
        \$\{?[\w.]+\}? | <[^>]*> | \{\{?[^}]*\}?\} | %\w+% |
        (?:x+|\*+|\.+|-+|_+) |
        (?:your|my|the|some|insert|enter|replace|example|dummy|fake|sample|test|changeme|placeholder)[\w-]* |
        (?:none|null|nil|true|false|undefined|redacted|hidden|secret|password|string|str|env|required)
    )$""",
    re.I | re.X,
)
_CODE_REFS = re.compile(r"^(?:os\.|process\.env|env\.|getenv|settings\.|config\.|self\.|import\b|\w+\()", re.I)


def looks_like_real_secret(v: str) -> bool:
    v = v.strip("\"'`")
    if len(v) < 6 or _PLACEHOLDER_VALUES.match(v) or _CODE_REFS.match(v):
        return False
    if re.fullmatch(r"\[[A-Z_]+_\d+\]", v):  # already one of our placeholders
        return False
    return True


# --------------------------------------------------------------------------- #
# rule table
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Rule:
    name: str
    entity: Entity
    pattern: re.Pattern[str]
    group: int | str = 0
    validate: Callable[[str, re.Match[str], str], bool] | None = None
    score: float = 0.99


def _ctx_before(text: str, m: re.Match[str], width: int = 40) -> str:
    return text[max(0, m.start() - width) : m.start()].lower()


def _phone_ok(v: str, m: re.Match[str], text: str) -> bool:
    digits = re.sub(r"\D", "", v)
    if not 9 <= len(digits) <= 15:
        return False
    if re.fullmatch(r"(?:19|20)\d\d[-./](?:0?[1-9]|1[0-2])[-./]\d{1,2}", v.strip()):
        return False  # a date
    if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", v.strip()):
        return False  # an IP
    if v.startswith(("+", "(")):
        return True
    ctx = _ctx_before(text, m)
    if re.search(r"phone|mobile|cell|tel\b|call|text me|whatsapp|contact|fax|reach (?:me|us)|number", ctx):
        return True
    has_sep = bool(re.search(r"[\s.-]", v))
    return has_sep and len(digits) >= 10 or (digits.startswith("0") and len(digits) in (10, 11) and has_sep)


def _card_ok(v: str, m: re.Match[str], text: str) -> bool:
    d = re.sub(r"\D", "", v)
    return 13 <= len(d) <= 19 and d[0] in "3456" and luhn_ok(d)


def _ip_ok(v: str, m: re.Match[str], text: str) -> bool:
    try:
        ip = ipaddress.ip_address(v)
    except ValueError:
        return False
    if ip.is_loopback or ip.is_unspecified:
        return False
    # "1.2.3.4" style version numbers: require a separator-free context
    before = text[max(0, m.start() - 1) : m.start()]
    return before not in ("v", "V")


def _entropy_ok(v: str, m: re.Match[str], text: str) -> bool:
    if not (re.search(r"[a-z]", v) and re.search(r"[A-Z]", v) and re.search(r"\d", v)):
        return False
    if re.fullmatch(r"[0-9a-fA-F]+", v):  # hashes / uuids are not secrets
        return False
    if re.search(r"(?:/|\\)", v) and not re.search(r"[+=]", v):  # paths
        return False
    return shannon_entropy(v) >= 4.3


def _secret_value_ok(v: str, m: re.Match[str], text: str) -> bool:
    return looks_like_real_secret(v)


def _api_value_ok(v: str, m: re.Match[str], text: str) -> bool:
    if not looks_like_real_secret(v) or v.isdigit():
        return False
    # "secret_key = development" is config, not a secret: want digits, mixed case, symbols or length
    return bool(re.search(r"\d", v) or (re.search(r"[a-z]", v) and re.search(r"[A-Z]", v))
                or re.search(r"[^A-Za-z0-9_.-]", v) or len(v) >= 20)


def _has_digit(v: str, m: re.Match[str], text: str) -> bool:
    return bool(re.search(r"\d", v))


def _nhs_ok(v: str, m: re.Match[str], text: str) -> bool:
    return nhs_ok(v) and "nhs" in _ctx_before(text, m, 30)


def _ssn_ctx(v: str, m: re.Match[str], text: str) -> bool:
    return bool(re.search(r"ssn|social security", _ctx_before(text, m, 30)))


_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE = (
    r"(?:\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"
    r"|\d{4}-\d{1,2}-\d{1,2}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}\.?,?\s+\d{{4}}"
    rf"|{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}})"
)

I = re.I
RULES: tuple[Rule, ...] = (
    # ---------------- secrets ----------------
    Rule("private_key", Entity.PRIVATE_KEY, re.compile(
        r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]+?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
    Rule("jwt", Entity.JWT, re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    Rule("conn_string", Entity.CONNECTION_STRING, re.compile(
        r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?|mssql|sqlserver|clickhouse)://"
        r"[^\s:/@'\"]+:[^\s@'\"]+@[^\s'\"<>]+", I)),
    Rule("url_password", Entity.PASSWORD, re.compile(r"\bhttps?://[^\s:/@'\"]+:([^\s@/'\"]+)@", I), group=1),
    Rule("openai_anthropic", Entity.API_KEY, re.compile(r"\bsk-(?:ant-|proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}")),
    Rule("github", Entity.API_KEY, re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})")),
    Rule("gitlab", Entity.API_KEY, re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}")),
    Rule("aws_access_key", Entity.API_KEY, re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    Rule("aws_secret", Entity.API_KEY, re.compile(
        r"aws_?secret_?(?:access_?)?key\W{0,4}[:=]\W{0,3}([A-Za-z0-9/+=]{40})(?![A-Za-z0-9/+=])", I), group=1),
    Rule("google", Entity.API_KEY, re.compile(r"\bAIza[0-9A-Za-z_-]{35}")),
    Rule("slack_token", Entity.API_KEY, re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    Rule("slack_webhook", Entity.API_KEY, re.compile(r"https://hooks\.slack\.com/services/[A-Za-z0-9/_-]+")),
    Rule("stripe_paystack", Entity.API_KEY, re.compile(r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}")),
    Rule("flutterwave", Entity.API_KEY, re.compile(r"\bFLW(?:SEC|PUB)K(?:_TEST)?-[A-Za-z0-9]{16,}-X\b")),
    Rule("huggingface", Entity.API_KEY, re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    Rule("groq", Entity.API_KEY, re.compile(r"\bgsk_[A-Za-z0-9]{40,}")),
    Rule("sendgrid", Entity.API_KEY, re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{30,}")),
    Rule("npm", Entity.API_KEY, re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
    Rule("twilio", Entity.API_KEY, re.compile(r"\bSK[0-9a-fA-F]{32}\b")),
    Rule("assigned_password", Entity.PASSWORD, re.compile(
        r"\b(?:[A-Za-z0-9]+[_-])*(?:password|passwd|pwd|passphrase|pass)(?:[_-][A-Za-z0-9]+)*"
        r"\\?[\"']?\s*(?:[:=]|=>)\s*\\?[\"']?([^\s\"'\\,;{}()<>]{4,})", I),
        group=1, validate=_secret_value_ok),
    Rule("assigned_secret", Entity.API_KEY, re.compile(
        # compound names too: AWS_SECRET_ACCESS_KEY, stripe-api-key, x_auth_token ...
        r"\b(?:[A-Za-z0-9]+[_-])*(?:api[_-]?key|apikey|secret|client[_-]?secret|access[_-]?token|auth[_-]?token|"
        r"bearer[_-]?token|refresh[_-]?token|private[_-]?key|signing[_-]?key|token)(?:[_-][A-Za-z0-9]+)*"
        r"\\?[\"']?\s*(?:[:=]|=>)\s*\\?[\"']?([^\s\"'\\,;{}()<>]{8,})", I),
        group=1, validate=_api_value_ok),
    Rule("bearer_header", Entity.API_KEY, re.compile(r"\bBearer\s+([A-Za-z0-9._~+/-]{20,}=*)"), group=1,
         validate=_secret_value_ok),
    Rule("spoken_password", Entity.PASSWORD, re.compile(
        r"\b(?:password|passcode|pass code|pin(?: code)?)\s+(?:is|was|=|:)\s*[\"'“]?([^\s\"'”]{4,}?)[\"'”]?(?=[\s,;.!?]*(?:\s|$))", I),
        group=1, validate=_secret_value_ok),
    Rule("high_entropy", Entity.API_KEY, re.compile(r"(?<![\w/+-])[A-Za-z0-9_+/-]{32,256}={0,2}(?![\w/+=-])"),
         validate=_entropy_ok, score=0.7),
    # ---------------- contact / identity ----------------
    Rule("email", Entity.EMAIL, re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
    Rule("credit_card", Entity.CREDIT_CARD, re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])"), validate=_card_ok),
    Rule("iban", Entity.IBAN, re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}\b"),
         validate=lambda v, m, t: iban_ok(v)),
    Rule("ssn", Entity.SSN, re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    Rule("ssn_bare", Entity.SSN, re.compile(r"\b(?!000|666|9\d\d)\d{9}\b"), validate=_ssn_ctx),
    Rule("nhs", Entity.NHS_NUMBER, re.compile(r"\b\d{3}[ -]?\d{3}[ -]?\d{4}\b"), validate=_nhs_ok),
    Rule("phone", Entity.PHONE, re.compile(
        r"(?<![\w+])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{1,4}\)[\s.-]?)?\d{2,5}(?:[\s.-]?\d{2,5}){1,4}(?![\w])"),
        validate=_phone_ok, score=0.9),
    Rule("ipv4", Entity.IP_ADDRESS, re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"), validate=_ip_ok),
    Rule("ipv6", Entity.IP_ADDRESS, re.compile(r"(?<![\w:])(?:[0-9A-Fa-f]{1,4}:){2,7}[0-9A-Fa-f]{1,4}(?![\w:])"),
         validate=_ip_ok),
    # ---------------- health / dates (context-anchored) ----------------
    Rule("dob", Entity.DATE_OF_BIRTH, re.compile(
        rf"\b(?:dob|d\.o\.b\.?|date of birth|birth ?date|birthday|born(?: on)?)\W{{0,3}}({_DATE})", I), group=1),
    Rule("mrn", Entity.MEDICAL_RECORD_NUMBER, re.compile(
        r"\b(?:mrn|medical record(?: number| no\.?| #)?|patient (?:id|number|no\.?)|hospital (?:number|no\.?))"
        r"\s*[:#]?\s*([A-Z0-9][A-Z0-9-]{4,15})\b", I), group=1, validate=_has_digit),
    Rule("insurance", Entity.HEALTH_INSURANCE_ID, re.compile(
        r"\b(?:member id|policy (?:number|no\.?|#)|insurance (?:id|number|no\.?)|subscriber id|"
        r"medicare(?: number| no\.?| id)?|medicaid(?: number| id)?|nhis(?: number| no\.?| id)?|hmo (?:id|number))"
        r"\s*[:#]?\s*([A-Z0-9][A-Z0-9-]{5,20})\b", I), group=1, validate=_has_digit),
)

# Higher number wins when two spans overlap.
PRIORITY: dict[str, int] = {"secret": 3, "rule": 2, "model": 1}


class RuleDetector:
    name = "rule"

    def __init__(self, rules: Iterable[Rule] = RULES, disabled: Iterable[str] = ()):
        off = set(disabled)
        self.rules = tuple(r for r in rules if r.name not in off and r.entity.value not in off)

    def detect(self, text: str) -> list[Span]:
        from ..entities import SECRET_ENTITIES

        out: list[Span] = []
        for rule in self.rules:
            for m in rule.pattern.finditer(text):
                value = m.group(rule.group)
                if not value:
                    continue
                if rule.validate and not rule.validate(value, m, text):
                    continue
                start, end = m.span(rule.group)
                # trim trailing sentence punctuation captured by greedy groups
                # (explicit "password: X" / "token = X" values keep every character)
                while end > start and text[end - 1] in ".,;:!?)]}" and rule.name not in (
                    "private_key", "assigned_password", "assigned_secret", "conn_string",
                ):
                    end -= 1
                source = "secret" if rule.entity in SECRET_ENTITIES else "rule"
                out.append(Span(start, end, rule.entity, rule.score, source))
        return out
