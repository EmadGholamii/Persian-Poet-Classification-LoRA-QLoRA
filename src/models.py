"""GPT-2 feature extractor, PEFT adapters, and fully trained FP32 classifier."""
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from .config import target_module_names


def get_device(method):
    if method == "qlora" and not torch.cuda.is_available():
        raise RuntimeError("This QLoRA workflow requires a CUDA GPU and compatible bitsandbytes.")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither a padding nor EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


class PoetClassifier(nn.Module):
    def __init__(self, backbone, num_labels):
        super().__init__()
        self.backbone = backbone
        device = backbone.get_input_embeddings().weight.device
        self.classifier = nn.Linear(backbone.config.hidden_size, num_labels, device=device, dtype=torch.float32)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        hidden = outputs.last_hidden_state
        # Tokenizer uses right-padding, so mask sum - 1 is the final real token.
        lengths = attention_mask.sum(dim=1)
        if torch.any(lengths <= 0):
            raise ValueError("Input cannot be entirely padding.")
        last = lengths.to(hidden.device) - 1
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
        logits = self.classifier(pooled.to(self.classifier.weight.dtype))
        loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return loss, logits


def build_classifier(config, num_labels, tokenizer):
    config.validate()
    if num_labels < 1:
        raise ValueError("At least one label is required.")
    device = get_device(config.method)
    if config.method == "qlora":
        from transformers import BitsAndBytesConfig
        # Match historical NF4 and double quantization with FP16 compute.
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModel.from_pretrained(
            config.model_name,
            quantization_config=quantization,
            device_map={"": device.index or 0},
            torch_dtype=torch.float16,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = AutoModel.from_pretrained(config.model_name, torch_dtype=dtype).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    limit = getattr(model.config, "n_positions", getattr(model.config, "max_position_embeddings", None))
    if limit is not None and config.max_length > limit:
        raise ValueError(f"max_length={config.max_length} exceeds the model context ({limit}).")
    targets = target_module_names((name for name, _ in model.named_modules()), config.adapter_scope)
    adapter = LoraConfig(r=config.rank, lora_alpha=config.alpha, lora_dropout=config.dropout,
                         target_modules=targets, bias="none", task_type="FEATURE_EXTRACTION",
                         fan_in_fan_out=config.method == "lora")
    backbone = get_peft_model(model, adapter)
    classifier = PoetClassifier(backbone, num_labels)
    # The quantized backbone must not be moved with .to().
    return classifier, device, targets


def count_parameters(model):
    return {
        "stored_numel": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "adapter_params": sum(p.numel() for name, p in model.named_parameters()
                              if p.requires_grad and "lora_" in name),
        "classifier_params": sum(p.numel() for name, p in model.named_parameters()
                                if p.requires_grad and name.startswith("classifier.")),
    }


def snapshot_trainables(model):
    """Independent CPU snapshot; cloning is necessary even if training on CPU."""
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def restore_trainables(model, state):
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(parameters) != set(state):
        raise ValueError("Checkpoint does not match the model's trainable parameter names.")
    with torch.no_grad():
        for name, p in parameters.items():
            if p.shape != state[name].shape:
                raise ValueError(f"Checkpoint shape mismatch: {name}")
            p.copy_(state[name].to(device=p.device, dtype=p.dtype))
