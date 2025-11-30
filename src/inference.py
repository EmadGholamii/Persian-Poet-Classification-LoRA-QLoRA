"""Predict a poet from a newly trained local checkpoint."""
from dataclasses import fields
from pathlib import Path
import json
import argparse

import torch

from .config import TrainConfig
from .data import normalize_persian
from .models import load_tokenizer, build_classifier, restore_trainables


def predict(text, run_directory, top_k=3):
    if not isinstance(text, str) or not normalize_persian(text):
        raise ValueError("Supply nonempty Persian text.")
    directory = Path(run_directory)
    saved = json.loads((directory / "configuration.json").read_text(encoding="utf-8"))
    config = TrainConfig(**{f.name: saved[f.name] for f in fields(TrainConfig)})
    labels = saved["class_labels"]
    tokenizer = load_tokenizer(config.model_name)
    model, device, targets = build_classifier(config, len(labels), tokenizer)
    if targets != saved["adapter_targets"]:
        raise ValueError("Current model's adapter targets differ from the checkpoint.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    state = torch.load(directory / "trainable_state.pt", map_location="cpu", weights_only=True)
    restore_trainables(model, state)
    inputs = tokenizer(normalize_persian(text), truncation=True, max_length=config.max_length, return_tensors="pt")
    model.eval()
    with torch.no_grad():
        _, logits = model(input_ids=inputs["input_ids"].to(device), attention_mask=inputs["attention_mask"].to(device))
        values, indices = logits.softmax(dim=-1).topk(min(top_k, len(labels)), dim=-1)
    return [{"poet": labels[i], "score": float(v)} for i, v in zip(indices[0].tolist(), values[0].tolist())]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--text", required=True)
    p.add_argument("--top-k", type=int, default=3)
    a = p.parse_args()
    print(json.dumps(predict(a.text, a.run, a.top_k), ensure_ascii=False, indent=2))
