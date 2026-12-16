---
license: apache-2.0
language: [en]
library_name: onnxruntime
pipeline_tag: token-classification
base_model: distilbert-base-cased
tags: [pii, redaction, privacy, ner, onnx, healthcare]
---

# redactyl-ner

A small token classifier that finds the **contextual** personal data in text sent to LLMs: `PERSON`, `ADDRESS`, `MEDICAL_CONDITION` and `MEDICATION`. It's the model half of [redactyl](https://github.com/OgDaiz/redactyl), a local proxy that redacts prompts before they reach a cloud LLM and restores the real values in the response. Structured data and secrets (emails, phone numbers, cards, IBANs, API keys and so on) are handled by redactyl's rule detectors, not by this model.

| | |
|---|---|
| Base | `distilbert-base-cased` (66M params) |
| Format | ONNX, int8 dynamic quantization (`model.int8.onnx`), fp32 also included |
| Runtime | CPU, `onnxruntime` + `tokenizers`, no PyTorch needed |
| Labels | BIO over PERSON, ADDRESS, MEDICAL_CONDITION, MEDICATION |
| License | Apache-2.0 |

## Training data

100% synthetic, produced by `training/generate_data.py`: about 70 templates covering chat prompts, emails, clinical notes, support tickets, code, JSON and CSV, plus hard-negative templates. They're filled with Faker values from 14 locales, hand-written Nigerian and African names and addresses, and curated lists of about 120 conditions and about 160 medications. 12% of examples are lowercased to mimic casual typing. No real personal data was used.

The test split uses **held-out** names, conditions and medications, so the scores measure generalization to unseen values, not memorization.

## Evaluation

v0.1 (625 CPU steps, int8, threshold 0.5): leak rate 0.12% on the synthetic held-out test, 1.8% on 30 hand-written prompts (exact-span F1 0.98 / 0.88), about 32 ms per prompt on one CPU. Full table in the redactyl README. Two sets are reported:

- `data/test.jsonl`: synthetic, held-out vocabulary.
- `training/eval/realistic.jsonl`: 30 hand-written prompts in styles the templates don't cover. This is small and only a sanity check.

## Limitations

- Mostly English. Names in non-Latin scripts are poorly covered.
- Template-generated data has limited syntactic variety, so real-world recall is lower than synthetic-test recall.
- Indirect identifiers (job titles plus small towns, rare events) aren't detected.
- Don't use it as the only control for regulated data (HIPAA, GDPR). It reduces exposure; it doesn't guarantee anonymization.
