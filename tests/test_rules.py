import pytest

from redactyl.detectors import RuleDetector
from redactyl.detectors.rules import iban_ok, luhn_ok, nhs_ok

det = RuleDetector()

# assembled at runtime so GitHub secret scanning doesn't flag the fake key in source
FAKE_PAYSTACK = "sk_" + "live_" + "3f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a"


def found(text):
    return {(sp.entity.value, sp.text(text)) for sp in det.detect(text)}


@pytest.mark.parametrize(
    "text,entity,value",
    [
        ("mail me at jane.doe+work@example.co.uk thanks", "EMAIL", "jane.doe+work@example.co.uk"),
        ("call +234 803 123 4567 tomorrow", "PHONE", "+234 803 123 4567"),
        ("my phone is 0803 123 4567", "PHONE", "0803 123 4567"),
        ("US line (415) 555-2671", "PHONE", "(415) 555-2671"),
        ("card 4111 1111 1111 1111 exp 12/29", "CREDIT_CARD", "4111 1111 1111 1111"),
        ("IBAN GB82 WEST 1234 5698 7654 32 please", "IBAN", "GB82 WEST 1234 5698 7654 32"),
        ("SSN 123-45-6789", "SSN", "123-45-6789"),
        ("NHS number 943 476 5919", "NHS_NUMBER", "943 476 5919"),
        ("server at 10.24.3.17 is down", "IP_ADDRESS", "10.24.3.17"),
        ("DOB: 04/07/1988", "DATE_OF_BIRTH", "04/07/1988"),
        ("she was born on March 3, 1979 in Lagos", "DATE_OF_BIRTH", "March 3, 1979"),
        ("MRN: A0045821", "MEDICAL_RECORD_NUMBER", "A0045821"),
        ("Member ID: XJH448812001", "HEALTH_INSURANCE_ID", "XJH448812001"),
        ("OPENAI_API_KEY=sk-proj-abcDEF1234567890ghijKLMNOP", "API_KEY", "sk-proj-abcDEF1234567890ghijKLMNOP"),
        ("key sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWx-yz", "API_KEY", "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWx-yz"),
        ("token ghp_0123456789abcdefghijABCDEFGHIJ0123456789", "API_KEY", "ghp_0123456789abcdefghijABCDEFGHIJ0123456789"),
        ("aws AKIAIOSFODNN7EXAMPLE", "API_KEY", "AKIAIOSFODNN7EXAMPLE"),
        ("paystack " + FAKE_PAYSTACK, "API_KEY", FAKE_PAYSTACK),
        ('{"password": "Hunter2!x"}', "PASSWORD", "Hunter2!x"),
        ("my password is tr0ub4dor&3.", "PASSWORD", "tr0ub4dor&3"),
        ("DATABASE_URL=postgres://admin:s3cr3t@db.internal:5432/app", "CONNECTION_STRING",
         "postgres://admin:s3cr3t@db.internal:5432/app"),
        ("Authorization: Bearer abcDEF123456ghiJKL789012mnoPQR", "API_KEY", "abcDEF123456ghiJKL789012mnoPQR"),
        ("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
         "JWT", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"),
    ],
)
def test_detects(text, entity, value):
    assert (entity, value) in found(text)


def test_private_key_block():
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA7\nabc==\n-----END RSA PRIVATE KEY-----"
    assert ("PRIVATE_KEY", pem) in found(f"here:\n{pem}\nbye")


@pytest.mark.parametrize(
    "text",
    [
        "version 1.2.3 released on 2024-05-01",
        "the answer is 42 and the year 2023",
        "git commit 3f786850e387550fdab836ed7e6dc881de23001b",
        "uuid 123e4567-e89b-12d3-a456-426614174000",
        "api_key = os.environ['OPENAI_API_KEY']",
        'password: "<your-password>"',
        "token: ${GITHUB_TOKEN}",
        "localhost is 127.0.0.1",
        "card number 4111 1111 1111 1112",  # fails Luhn
        "order #123456789 shipped",
        "path /usr/local/lib/python3.11/site-packages/foo",
    ],
)
def test_no_false_positives(text):
    assert found(text) == set(), found(text)


def test_validators():
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    assert iban_ok("GB82WEST12345698765432") and not iban_ok("GB82WEST12345698765433")
    assert nhs_ok("9434765919") and not nhs_ok("9434765918")


@pytest.mark.parametrize(
    "text,value",
    [
        ("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"),
        ("STRIPE_API_KEY: 'Zk29xQpL0mN3vB7c'", "Zk29xQpL0mN3vB7c"),
        ("x_auth_token = abc123DEF456ghi", "abc123DEF456ghi"),
        ("DB_PASSWORD=Sup3rS3cret", "Sup3rS3cret"),
    ],
)
def test_compound_secret_names(text, value):
    assert value in {sp.text(text) for sp in det.detect(text)}


@pytest.mark.parametrize("text", ["max_tokens = 1000000", "tokenizer_name = bert-base-cased",
                                  "secret_key = development", "token_count: 12345678"])
def test_secret_name_false_positives(text):
    assert found(text) == set(), found(text)


def test_entropy_rule_stops_at_equals():
    key = "sk-" + "proj-8fJk2LmQ9xZp4RtY7vBn3HsW1cDe6GaU"
    text = f"OPENAI_API_KEY={key}"
    assert {sp.text(text) for sp in det.detect(text)} == {key}


def test_person_prefix_trim():
    from redactyl.detectors.model import _trim_person_prefix
    for text, expect in [("coworker Yusuf", "Yusuf"), ("Employee Marcus Whitfield", "Marcus Whitfield"),
                         ("yo jake", "jake"), ("Pastor Okeke", "Okeke"), ("Ada Lovelace", "Ada Lovelace")]:
        assert text[_trim_person_prefix(text, 0, len(text)):] == expect


def test_explicit_password_keeps_trailing_punctuation():
    text = "DB pass: hunter2Xy!"
    assert "hunter2Xy!" in {sp.text(text) for sp in det.detect(text)}


def test_address_suffix_trim():
    from redactyl.detectors.model import _trim_address_suffix
    for text, expect in [("5 Opebi Road takes", "5 Opebi Road"), ("12 Main Street", "12 Main Street"),
                         ("Flat 4, 19 Elm Grove, apt", "Flat 4, 19 Elm Grove, apt"),
                         ("8800 sunset blvd apt 12", "8800 sunset blvd apt 12")]:
        assert text[:_trim_address_suffix(text, 0, len(text))] == expect
