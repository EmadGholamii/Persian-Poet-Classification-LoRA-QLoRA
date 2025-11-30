"""Experiment configuration and GPT-2 adapter target selection."""
from dataclasses import dataclass
import re

MODEL_NAME = "HooshvareLab/gpt2-fa"


@dataclass(frozen=True)
class TrainConfig:
    method: str = "lora"
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.1
    max_length: int = 1024
    batch_size: int = 16
    epochs: int = 5
    patience: int = 1
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42
    split_policy: str = "clean"
    adapter_scope: str = "attention"
    model_name: str = MODEL_NAME

    def validate(self):
        if self.method not in ("lora", "qlora"):
            raise ValueError("method must be lora or qlora.")
        if self.split_policy not in ("clean", "historical"):
            raise ValueError("Unknown split policy.")
        if self.adapter_scope not in ("attention", "original"):
            raise ValueError("Unknown adapter scope.")
        if min(self.rank, self.alpha, self.max_length, self.batch_size, self.epochs, self.patience) < 1:
            raise ValueError("Positive rank, alpha, length, batch size, epochs and patience required.")
        if not 0 <= self.dropout < 1 or not 0 <= self.warmup_ratio < 1 or self.lr <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimization settings.")
        return self


def target_module_names(names, scope="attention"):
    """Use fully qualified GPT-2 projections; avoid suffix matching MLP by accident."""
    if scope not in ("attention", "original"):
        raise ValueError("Invalid adapter scope.")
    pattern = r"(?:^|\.)h\.\d+\.attn\.(?:c_attn|c_proj)$"
    mlp = r"(?:^|\.)h\.\d+\.mlp\.c_proj$"
    result = sorted({name for name in names if re.search(pattern, name) or
                     (scope == "original" and re.search(mlp, name))})
    if not result:
        raise ValueError("No GPT-2 projection modules matched.")
    return result
