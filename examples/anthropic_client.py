"""Use the official Anthropic SDK through redactyl.

    redactyl serve --model models/redactyl-ner/onnx
    ANTHROPIC_API_KEY=sk-ant-... python examples/anthropic_client.py
"""

import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:8787/anthropic")

with client.messages.stream(
    model="claude-sonnet-5-5",
    max_tokens=400,
    messages=[{
        "role": "user",
        "content": "My API key sk-proj-8fJk2LmQ9xZp4RtY7vBn3HsW1cDe6GaU stopped working and my name is "
                   "Funke Adeyemi. Write a support email to the vendor for me.",
    }],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
print()
