from redactyl.redactor import Rehydrator
from redactyl.stream import StreamRehydrator

TEXT = (
    "Patient Ada Lovelace (DOB: 12/10/1985, email ada@lovelace.io) has type 2 diabetes "
    "and takes metformin. Ada Lovelace lives at 14 Allen Avenue, Ikeja. Key: sk-proj-ABCdef1234567890GHIjklmnop"
)


def test_redacts_everything(redactor):
    red, vault = redactor.redact(TEXT)
    for secret in ("Ada Lovelace", "12/10/1985", "ada@lovelace.io", "type 2 diabetes", "metformin",
                   "14 Allen Avenue", "sk-proj-"):
        assert secret not in red
    assert red.count("[PERSON_1]") == 2  # same value -> same placeholder
    assert "[MEDICAL_CONDITION_1]" in red and "[API_KEY_1]" in red


def test_roundtrip(redactor):
    red, vault = redactor.redact(TEXT)
    assert Rehydrator(vault)(red) == TEXT


def test_rehydrate_tolerates_llm_mangling(redactor):
    _, vault = redactor.redact("Write to Ada Lovelace at ada@lovelace.io")
    r = Rehydrator(vault)
    reply = "Dear [person_1], I emailed [ EMAIL-1 ]. Thanks PERSON_1! Unknown [PERSON_9] stays."
    assert r(reply) == "Dear Ada Lovelace, I emailed ada@lovelace.io. Thanks Ada Lovelace! Unknown [PERSON_9] stays."


def test_stable_numbering_across_turns(redactor):
    v1 = redactor.new_vault()
    a, _ = redactor.redact_many(["Hi I'm Ada Lovelace"], v1)
    v2 = redactor.new_vault()
    b, _ = redactor.redact_many(["Hi I'm Ada Lovelace", "ok", "and Chidi Okonkwo too, plus Ada Lovelace"], v2)
    assert a[0] == b[0]
    assert "[PERSON_2]" in b[2] and "[PERSON_1]" in b[2]


def test_propagation_catches_missed_mentions(redactor):
    # the model (fake) only knows "Grace" as a name inside its gazetteer; the email local-part
    # is not a name. But a known secret repeated without its key= context is still caught.
    texts = ["api_key=Zx81kq92LmPq77ab", "remember Zx81kq92LmPq77ab later"]
    out, _ = redactor.redact_many(texts, redactor.new_vault())
    assert "Zx81kq92LmPq77ab" not in out[1]


def test_existing_placeholder_text_is_not_reused(redactor):
    red, vault = redactor.redact("The template says [PERSON_1] but the patient is Ada Lovelace")
    assert "[PERSON_1] but" in red and "[PERSON_2]" in red
    assert Rehydrator(vault)("[PERSON_2]") == "Ada Lovelace"
    assert Rehydrator(vault)("[PERSON_1]") == "[PERSON_1]"


def test_json_escape_mode():
    # tool-call arguments are JSON inside a string: restored values must be escaped
    import json

    from redactyl.entities import Entity
    from redactyl.vault import Vault

    vault = Vault()
    real = 'quote " and backslash \\ and\nnewline'
    ph = vault.placeholder_for(Entity.PASSWORD, real)
    out = Rehydrator(vault)(f'{{"pw": "{ph}"}}', json_escape=True)
    assert json.loads(out)["pw"] == real


def test_stream_split_placeholders(redactor):
    _, vault = redactor.redact("Ada Lovelace, ada@lovelace.io")
    full = "Hello [PERSON_1], your mail [EMAIL_1] is set. Bye PERSON_1"
    expected = "Hello Ada Lovelace, your mail ada@lovelace.io is set. Bye Ada Lovelace"
    for size in (1, 2, 3, 5, 7, 11):
        s = StreamRehydrator(Rehydrator(vault))
        out = "".join(s.feed(full[i : i + size]) for i in range(0, len(full), size)) + s.flush()
        assert out == expected, size


def test_synthetic_mode_roundtrip(synth_redactor):
    text = "Ada Lovelace wrote to Chidi Okonkwo from ada@lovelace.io; Ada Lovelace has type 2 diabetes"
    red, vault = synth_redactor.redact(text)
    assert "Ada" not in red and "Chidi" not in red and "lovelace" not in red
    assert "[MEDICAL_CONDITION_1]" in red  # never swap meaning-bearing types for fakes
    assert "@example.com" in red
    assert Rehydrator(vault)(red) == text
    # the LLM uses just the fake first name
    fake_full = next(p for p, real in vault.to_real.items() if real == "Ada Lovelace")
    first = fake_full.split()[0]
    assert Rehydrator(vault)(f"Thanks, {first}!") == "Thanks, Ada!"


def test_synthetic_stream(synth_redactor):
    text = "Ada Lovelace"
    red, vault = synth_redactor.redact(text)
    full = f"Dear {red}, regards"
    for size in (1, 2, 4):
        s = StreamRehydrator(Rehydrator(vault))
        out = "".join(s.feed(full[i : i + size]) for i in range(0, len(full), size)) + s.flush()
        assert out == "Dear Ada Lovelace, regards"


def test_vault_repr_hides_values(redactor):
    _, vault = redactor.redact("Ada Lovelace")
    assert "Ada" not in repr(vault)
