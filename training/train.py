"""Fine-tune a small token classifier for redactyl and export it for the proxy.

CPU is enough (about 3 s/step on a laptop CPU: `--epochs 0.5` takes ~30 min); a GPU is
used automatically if present.

    python training/generate_data.py --out data
    python training/train.py --data data --out models/redactyl-ner
    python training/evaluate.py --model models/redactyl-ner --data data/test.jsonl

The output directory holds both the PyTorch checkpoint (for further training /
the Hugging Face Hub) and an `onnx/` folder the proxy loads with `--model`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from redactyl.entities import MODEL_ENTITIES  # noqa: E402

LABELS = ["O"] + [f"{p}-{e.value}" for e in MODEL_ENTITIES for p in ("B", "I")]
L2I = {l: i for i, l in enumerate(LABELS)}


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def encode(tok, ex: dict, max_len: int) -> dict:
    enc = tok(ex["text"], truncation=True, max_length=max_len, return_offsets_mapping=True)
    labels = []
    for s, e in enc["offset_mapping"]:
        if s == e:
            labels.append(-100)  # special tokens
            continue
        lab = "O"
        for sp in ex["spans"]:
            if s >= sp["start"] and e <= sp["end"] or (s < sp["end"] and e > sp["start"]):
                lab = ("B-" if s <= sp["start"] else "I-") + sp["label"]
                break
        labels.append(L2I[lab])
    enc.pop("offset_mapping")
    enc["labels"] = labels
    return enc


def collate(pad_id: int):
    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        labels = torch.full((len(batch), n), -100)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            mask[i, :k] = 1
            labels[i, :k] = torch.tensor(b["labels"])
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}
    return fn


@torch.no_grad()
def token_f1(model, loader, device) -> float:
    model.eval()
    tp = fp = fn = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        pred = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.argmax(-1)
        gold = batch["labels"]
        m = gold != -100
        tp += ((pred == gold) & (gold != 0) & m).sum().item()
        fp += ((pred != gold) & (pred != 0) & m).sum().item()
        fn += ((pred != gold) & (gold != 0) & m).sum().item()
    model.train()
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9)


def export_onnx(model, tok, out: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    onnx_dir = out / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    model = model.to("cpu").eval()
    dummy = tok("Export example for Ada Lovelace", return_tensors="pt")
    fp32 = onnx_dir / "model.onnx"
    torch.onnx.export(
        model, (dummy["input_ids"], dummy["attention_mask"]), str(fp32),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch", 1: "seq"}},
        opset_version=17, dynamo=False,
    )
    quantize_dynamic(str(fp32), str(onnx_dir / "model.int8.onnx"), weight_type=QuantType.QInt8)
    tok.backend_tokenizer.save(str(onnx_dir / "tokenizer.json"))
    (onnx_dir / "labels.json").write_text(json.dumps(LABELS), encoding="utf-8")
    print(f"exported ONNX model to {onnx_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="models/redactyl-ner")
    ap.add_argument("--base", default="distilbert-base-cased",
                    help="any HF encoder with a fast tokenizer, e.g. distilbert-base-cased, "
                         "bert-base-multilingual-cased, answerdotai/ModernBERT-base")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="use only N training examples (smoke tests)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Path(a.data)
    out = Path(a.out)

    tok = AutoTokenizer.from_pretrained(a.base)
    assert tok.is_fast, "a fast tokenizer is required (offsets + tokenizer.json export)"
    model = AutoModelForTokenClassification.from_pretrained(
        a.base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I)
    model.to(device)

    train_rows = load(data / "train.jsonl")
    if a.limit:
        train_rows = train_rows[: a.limit]
    test_rows = load(data / "test.jsonl")[:1000]
    train = [encode(tok, ex, a.max_len) for ex in train_rows]
    test = [encode(tok, ex, a.max_len) for ex in test_rows]
    # bucket by length -> far less padding on CPU
    train.sort(key=lambda x: len(x["input_ids"]))
    batches = [train[i : i + a.batch] for i in range(0, len(train), a.batch)]
    test_loader = DataLoader(test, batch_size=64, collate_fn=collate(tok.pad_token_id))
    coll = collate(tok.pad_token_id)

    steps = math.ceil(len(batches) * a.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    print(f"device={device} base={a.base} train={len(train)} steps={steps}")

    model.train()
    step, t0 = 0, time.time()
    while step < steps:
        random.shuffle(batches)
        for b in batches:
            if step >= steps:
                break
            batch = {k: v.to(device) for k, v in coll(b).items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0 or step == steps:
                print(f"step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
            if step % 500 == 0:
                print(f"  held-out token F1: {token_f1(model, test_loader, device):.4f}", flush=True)

    print(f"final held-out token F1 (unseen names/terms): {token_f1(model, test_loader, device):.4f}")
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    export_onnx(model, tok, out)


if __name__ == "__main__":
    main()
