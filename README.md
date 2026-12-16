# redactyl

**A local-first privacy proxy for LLM APIs.** redactyl sits between your app and OpenAI, Anthropic or any OpenAI-compatible API. Before a prompt leaves your machine, it finds the sensitive parts and swaps them for placeholders: names, addresses, health information, API keys, passwords, card numbers and so on. When the response comes back, it puts the real values back in.

```
your app ──▶ redactyl (localhost) ──▶ cloud LLM
  "Email Ada Lovelace about    "Email [PERSON_1] about       sees only placeholders
   her metformin refill"        her [MEDICATION_1] refill"
                     ◀── "Hi Ada Lovelace, ..." ◀── "Hi [PERSON_1], ..."
```

- **Runs locally on CPU.** A small int8 ONNX model (about 65 MB) plus rule-based detectors. There's no PyTorch at runtime and no GPU is needed.
- **No code changes.** Point your SDK's base URL at redactyl. It supports OpenAI Chat Completions, Responses, Completions and Embeddings, plus Anthropic Messages.
- **Streaming works.** It rehydrates server-sent events chunk by chunk, even when a placeholder is split across chunks (`[PER` + `SON_1]`). It also rehydrates tool-call arguments, with correct JSON escaping.
- **Fails closed.** If detection crashes, the request is refused, not sent unredacted. Unknown POST routes are refused too.
- **Real values are never written to disk or logs.** The mapping lives in memory for a single request. Logs record entity counts only.

## Quick start

```bash
pip install -e .                      # Python 3.10+
redactyl download-model               # ~41 MB, checksum-verified, into ~/.cache/redactyl
redactyl serve
```

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8787/openai/v1
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787/anthropic
```

Your existing code now goes through redactyl. To see what would be sent upstream without calling any API:

```bash
redactyl redact "I'm Ada Lovelace, DOB 12/10/1985, key sk-proj-abcDEF1234567890ghijKLMN"
# I'm [PERSON_1], DOB [DATE_OF_BIRTH_1], key [API_KEY_1]
```

There's also an HTTP endpoint for the same thing: `POST /redactyl/redact {"text": "..."}`. It never forwards anything.

The model weights aren't stored in git. `redactyl download-model` fetches them from the [v0.1.0 release](https://github.com/OgDaiz/redactyl/releases/tag/v0.1.0), or you can train your own (see [Training](#training-the-model)) and pass `--model path/to/onnx`.

## What it detects

| Detected by | Types |
|---|---|
| **Model** (needs context) | `PERSON`, `ADDRESS`, `MEDICAL_CONDITION`, `MEDICATION` |
| **Rules + checksums** | `EMAIL`, `PHONE`, `CREDIT_CARD` (Luhn), `IBAN` (mod-97), `SSN`, `NHS_NUMBER` (mod-11), `IP_ADDRESS`, `DATE_OF_BIRTH`, `MEDICAL_RECORD_NUMBER`, `HEALTH_INSURANCE_ID` (date of birth, record numbers and insurance IDs only with context such as "DOB:" or "MRN") |
| **Secrets** | `API_KEY` (OpenAI, Anthropic, GitHub, GitLab, AWS, Google, Slack, Stripe, Paystack, Flutterwave, Hugging Face, Groq, SendGrid, npm, Twilio, Bearer tokens, `*_SECRET=`/`*_TOKEN=` assignments, high-entropy strings), `PASSWORD`, `PRIVATE_KEY`, `CONNECTION_STRING`, `JWT` |

The split is deliberate. Anything with a fixed shape is handled by rules, which are exact and explainable, so the model only has to learn the things that need context.

**Propagation:** once a value has been found anywhere in a request, every other occurrence of it is redacted too, even where no detector fired on its own.

**Stable numbering:** placeholders are numbered in order of first appearance. As a chat grows, earlier turns keep the same placeholders, so the LLM stays consistent and provider prompt caching keeps working.

## Placeholder modes

- `tag` (default): `[PERSON_1]`, `[EMAIL_2]`. This is the most reliable option. Rehydration also accepts the ways LLMs tend to mangle tags: `[person_1]`, `[PERSON 1]`, bare `PERSON_1`.
- `synthetic`: realistic fakes for names, emails and phone numbers (`Maya Okafor`, `maya.okafor12@example.com`, `+1-555-0142`). The prompt reads more naturally to the LLM. If the model writes only the fake first name, the real first name is restored. Other types stay as tags, because swapping a diagnosis or a key for a "realistic" fake would change the meaning.

## Configuration

Settings come from `--flags`, `REDACTYL_*` environment variables, or a TOML file (`redactyl serve --config redactyl.toml`). See [`redactyl.example.toml`](redactyl.example.toml). Common changes:

```toml
openai_upstream = "https://openrouter.ai/api/v1"   # any OpenAI-compatible API
mode = "synthetic"
disabled = ["IP_ADDRESS", "high_entropy"]         # entity types or rule names
allow = ["Acme Corp", "support@acme.com"]         # never redact these
```

Docker:

```bash
docker build -t redactyl .
docker run -p 8787:8787 -v $PWD/models/redactyl-ner/onnx:/model -e REDACTYL_MODEL_DIR=/model redactyl
```

## Training the model

Everything runs on a CPU laptop: on a typical laptop CPU a step takes about 3 s, so `--epochs 0.5` (625 steps) takes about 30 minutes. A GPU is used automatically if present and makes a full `--epochs 2` run take minutes. A free Colab T4 is enough.

```bash
pip install -e ".[train]"
python training/generate_data.py --out data            # 20k synthetic examples, license-clean
python training/train.py --data data --out models/redactyl-ner
python training/evaluate.py --model models/redactyl-ner/onnx --data data/test.jsonl
python training/evaluate.py --model models/redactyl-ner/onnx --data training/eval/realistic.jsonl --show-errors 10
```

- **Data:** template-generated with [Faker](https://github.com/joke2k/faker) and the vocab lists in `training/vocab`. It includes Nigerian and other African, European, Latin American and South Asian names, casual lowercase text, code, JSON, CSV, clinical notes and hard negatives. Because there's no third-party dataset, there are no extra license terms.
- **Honest test split:** test examples use names, conditions and medications the model never saw in training.
- **Base model:** `distilbert-base-cased` (Apache-2.0) by default, chosen for CPU speed. Use `--base` to try `bert-base-multilingual-cased` for non-English text, or a larger encoder for accuracy.
- **Metrics:** `evaluate.py` reports per-entity precision/recall/F1, and also **leak rate**: the share of sensitive characters that would still reach the cloud. For a privacy tool, that's the number to watch.

## Results (v0.1 model)

`redactyl-ner` v0.1: `distilbert-base-cased`, 625 steps (half an epoch over 20k examples) on a laptop CPU, int8 ONNX, threshold 0.5.

| | Synthetic test (2,000, unseen names/terms) | Hand-written prompts (30) |
|---|---|---|
| **Leak rate** (sensitive chars that still reach the cloud) | **0.12%** | **1.8%** (rules only: 70%) |
| Over-redaction (non-sensitive chars redacted) | 3.0% | 3.7% |
| Exact-span F1, all types | 0.98 | 0.88 |
| PERSON F1 | 1.00 | 0.88 |
| MEDICAL_CONDITION F1 | 0.92 | 0.75 |
| MEDICATION F1 | 1.00 | 0.91 |
| ADDRESS F1 | 1.00 | 0.83 |
| Latency (rules + model, one CPU) | ~32 ms / prompt | ~33 ms / prompt |

How to read this:
- The synthetic numbers are optimistic, because the test set comes from the same templates (with unseen values).
- The hand-written set is small (30 prompts, 62 entities), so treat it as a sanity check, not a benchmark.
- Most "false positives" there are real health terms that weren't labeled ("blood pressure", "fever", "statins").
- Remaining misses: a username in a git author line (`kwame.asante`), and a surname right after a title ("Pastor Okeke").
- The model generalizes beyond its vocabulary lists. For example, it caught "hydroxyurea", which isn't in `training/vocab`.

The threshold was chosen to minimize leaks: raising it to 0.8 cuts a little over-redaction but raises the leak rate to 2.9%. A longer run (e.g. `--epochs 2` on a GPU), more template variety and real annotated data are the obvious next improvements. Contributions welcome.

## Limitations (read before relying on it)

- **No redactor is perfect.** The model can miss unusual names, indirect identifiers ("the only cardiologist in Oyo town") and PII inside images or files, which pass through untouched. Use redactyl to reduce exposure, not as a compliance guarantee.
- It's trained mainly on English. Other languages work partially at best.
- Redacting changes what the LLM sees. Tasks that depend on the actual value, like "is this email address valid?" or "what is the origin of this surname?", will get answers about a placeholder.
- The upstream API key in your `Authorization` header is forwarded as-is, because the provider needs it.
- Only the listed routes are redacted. Other POST routes are refused unless `passthrough_unknown = true`.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

Apache-2.0, for the code, the training data generator and the released model weights. See [LICENSE](LICENSE). It was chosen for its explicit patent grant and because it's the norm for model weights on the Hugging Face Hub. The base model, `distilbert-base-cased`, is also Apache-2.0.
