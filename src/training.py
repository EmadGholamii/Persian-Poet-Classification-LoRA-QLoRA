"""Shared LoRA/QLoRA training, validation checkpointing, and held-out evaluation."""
from dataclasses import asdict
from pathlib import Path
import argparse
import random
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm.auto import tqdm

from .config import TrainConfig
from .data import ROOT, load_splits
from .models import load_tokenizer, build_classifier, count_parameters, snapshot_trainables, restore_trainables
from .metrics import evaluate_predictions, write_csv, write_json


class PoetDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length):
        self.texts = frame["text"].tolist()
        self.labels = frame["label"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        enc = self.tokenizer(self.texts[index], max_length=self.max_length,
                             padding="max_length", truncation=True, return_tensors="pt")
        return {"input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": torch.tensor(self.labels[index], dtype=torch.long)}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(frame, tokenizer, config, shuffle=False):
    return DataLoader(PoetDataset(frame, tokenizer, config.max_length),
                      batch_size=config.batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(config.seed) if shuffle else None)


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    total_loss, n, all_true, all_pred = 0.0, 0, [], []
    for batch in tqdm(loader, desc="Evaluation", leave=False):
        batch = {key: value.to(device) for key, value in batch.items()}
        loss, logits = model(**batch)
        count = batch["labels"].size(0)
        total_loss += float(loss.item()) * count
        n += count
        all_true.extend(batch["labels"].cpu().tolist())
        all_pred.extend(logits.argmax(dim=-1).cpu().tolist())
    result, cm, per_class = evaluate_predictions(all_true, all_pred, num_classes)
    return {**result, "loss": total_loss / n}, cm, per_class


def train_experiment(config=TrainConfig(), data_dir=ROOT / "data" / "raw", output_dir=None):
    config.validate()
    set_seed(config.seed)
    splits, labels = load_splits(data_dir, config.split_policy)
    default_out = ROOT / "runs" / f"{config.method}_r{config.rank}_{config.adapter_scope}_{config.split_policy}"
    out = Path(output_dir) if output_dir else default_out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {out}. Choose a fresh directory.")
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(config.model_name)
    model, device, targets = build_classifier(config, len(labels), tokenizer)
    counts = count_parameters(model)
    if counts["trainable_params"] != counts["adapter_params"] + counts["classifier_params"]:
        raise RuntimeError("Unexpected trainable backbone parameters.")
    loaders = {name: make_loader(frame, tokenizer, config, name == "train") for name, frame in splits.items()}
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.lr, weight_decay=config.weight_decay)
    total_steps = len(loaders["train"]) * config.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(config.warmup_ratio * total_steps), total_steps)
    write_json(out / "configuration.json", {**asdict(config), "class_labels": labels, "adapter_targets": targets,
                                           "split_sizes": {k: len(v) for k, v in splits.items()}, **counts})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    history, best_f1, best_epoch, stale, best_state = [], -1.0, None, 0, None
    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_sum, samples = 0.0, 0
        for batch in tqdm(loaders["train"], desc=f"{config.method.upper()} r={config.rank}, epoch {epoch}"):
            optimizer.zero_grad(set_to_none=True)
            batch = {key: value.to(device) for key, value in batch.items()}
            loss, _ = model(**batch)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss: consider reducing the learning rate or using higher precision.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            count = batch["labels"].size(0)
            loss_sum += float(loss.item()) * count
            samples += count
        validation, _, _ = evaluate(model, loaders["val"], device, len(labels))
        history.append({"epoch": epoch, "train_loss": loss_sum / samples, "val_loss": validation["loss"],
                        "val_macro_f1": validation["macro_f1"], "val_micro_f1": validation["micro_f1"]})
        print(history[-1])
        write_csv(out / "training_history.csv", history)
        if validation["macro_f1"] > best_f1:
            best_f1, best_epoch, best_state, stale = validation["macro_f1"], epoch, snapshot_trainables(model), 0
            torch.save(best_state, out / "trainable_state.pt")
        else:
            stale += 1
            if stale >= config.patience:
                print(f"Early stopping after {epoch} epochs; best epoch {best_epoch}.")
                break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    duration = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else None
    if best_state is None:
        raise RuntimeError("No best validation checkpoint was captured.")
    restore_trainables(model, best_state)
    test, cm, per_class = evaluate(model, loaders["test"], device, len(labels))
    summary = {"method": config.method, "rank": config.rank, "adapter_scope": config.adapter_scope,
               "split_policy": config.split_policy, "epochs_run": len(history), "best_epoch": best_epoch,
               "best_val_macro_f1": best_f1, **counts, "train_time_sec": duration,
               "peak_gpu_allocated_mib": peak, **test}
    write_csv(out / "metrics.csv", [summary])
    write_csv(out / "class_metrics.csv", [{**row, "poet": labels[row["class_id"]]} for row in per_class])
    write_json(out / "confusion_matrix.json", cm)
    from .visualization import plot_single_confusion
    plot_single_confusion(cm, out / "confusion_matrix.png", title=f"{config.method.upper()} rank {config.rank}")
    return summary, cm, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="lora", choices=["lora", "qlora"])
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-policy", choices=["clean", "historical"], default="clean")
    parser.add_argument("--adapter-scope", choices=["attention", "original"], default="attention")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output-dir", type=Path)
    args = vars(parser.parse_args())
    directory, out = args.pop("data_dir"), args.pop("output_dir")
    summary, _, _ = train_experiment(TrainConfig(**args), directory, out)
    print(summary)


if __name__ == "__main__":
    main()
