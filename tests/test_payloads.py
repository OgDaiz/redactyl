from redactyl.payloads import StreamTransformer, redact_request, rehydrate_obj
from redactyl.redactor import Rehydrator


def test_responses_api_request_and_stream(redactor):
    body = {"model": "gpt", "instructions": "User is Ada Lovelace", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": "email ada@lovelace.io please"}]},
        {"type": "function_call_output", "call_id": "c1", "output": "{\"owner\": \"Ada Lovelace\"}"},
        {"type": "reasoning", "encrypted_content": "opaque", "summary": []},
    ]}
    vault = redactor.new_vault()
    red, counts = redact_request(body, redactor, vault)
    assert red["instructions"] == "User is [PERSON_1]"
    assert red["input"][0]["content"][0]["text"] == "email [EMAIL_1] please"
    assert red["input"][1]["output"] == "{\"owner\": \"[PERSON_1]\"}"
    assert red["input"][2] == body["input"][2]
    assert body["instructions"] == "User is Ada Lovelace"  # original not mutated

    t = StreamTransformer(Rehydrator(vault))
    reply = "Sent to [EMAIL_1], [PERSON_1]."
    out = []
    for i in range(0, len(reply), 3):
        out += t.process("response.output_text.delta", {"type": "response.output_text.delta", "item_id": "m",
                                                         "output_index": 0, "content_index": 0, "delta": reply[i:i + 3]})
    out += t.process("response.output_text.done", {"type": "response.output_text.done", "item_id": "m", "text": reply})
    deltas = "".join(d["delta"] for e, d in out if e == "response.output_text.delta")
    assert deltas == "Sent to ada@lovelace.io, Ada Lovelace."
    assert out[-1][1]["text"] == "Sent to ada@lovelace.io, Ada Lovelace."


def test_structural_fields_not_rehydrated(redactor):
    _, vault = redactor.redact("Ada Lovelace")
    obj = {"id": "[PERSON_1]", "model": "x", "content": "[PERSON_1]"}
    assert rehydrate_obj(obj, Rehydrator(vault)) == {"id": "[PERSON_1]", "model": "x", "content": "Ada Lovelace"}


def test_images_are_skipped(redactor):
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QWRhIExvdmVsYWNl"}},
        {"type": "text", "text": "who is Ada Lovelace"}]}]}
    red, _ = redact_request(body, redactor, redactor.new_vault())
    assert red["messages"][0]["content"][0] == body["messages"][0]["content"][0]
    assert red["messages"][0]["content"][1]["text"] == "who is [PERSON_1]"
