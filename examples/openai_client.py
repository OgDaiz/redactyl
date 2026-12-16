"""Use the official OpenAI SDK through redactyl. Nothing else in your app changes.

    redactyl serve --model models/redactyl-ner/onnx
    OPENAI_API_KEY=sk-... python examples/openai_client.py
"""

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/openai/v1")

prompt = (
    "Write a short, warm note to my patient Ada Lovelace (ada@lovelace.io) reminding her "
    "to keep taking her metformin for her type 2 diabetes. Sign it from Dr. Chidi Okonkwo."
)

# What OpenAI actually receives is something like:
#   "...my patient [PERSON_1] ([EMAIL_1]) reminding her to keep taking her [MEDICATION_1]
#    for her [MEDICAL_CONDITION_1]. Sign it from Dr. [PERSON_2]."
stream = client.chat.completions.create(
    model="gpt-4o-mini", messages=[{"role": "user", "content": prompt}], stream=True
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)  # real names come back
print()
