# Methodology and reproducibility

## Task and preprocessing

The task is single-label multiclass classification of Persian poems by poet, using 20 classes. The original course splits contain 10,000 training, 5,000 validation, and 2,000 test records. Three training texts are missing, yielding 9,997 training examples after basic cleaning. There are no missing poet labels in the supplied data.

The archive preserves the original split composition. The dataset audit finds 21, 5, and 2 excess duplicate rows within train, validation, and test, respectively, as well as 21 shared unique normalized texts between train/validation, 10 between train/test, and 5 between validation/test. No identical texts have conflicting labels. The new default removes exact normalized duplicates and split overlaps, leaving 9,976/4,974/1,983 examples. It does not detect near-duplicates or establish author-/work-level grouping.

Two classes (Saeb Tabrizi, ID 11, and Molana, ID 14) account for 61.5% of the historical test set. Class supports vary from 22 to 630. Macro F1 is therefore emphasized to give smaller classes equal weight. The original training token-length analysis gives median 167, mean 284.20, 95th percentile 904.2 and 99th percentile 2,132.28. A 1,024-token cap was selected; longer examples are truncated. See [length summary](../results/token_length_summary.csv).

## Model and experiment settings

The base model is `HooshvareLab/gpt2-fa`, accessed via Hugging Face Transformers. Its causal transformer produces hidden states; the last non-padding token representation is fed to a trainable 20-way linear classification layer. Right padding uses the tokenizer's EOS token with an attention mask. Cross-entropy is minimized.

| Setting | Value |
|---|---|
| Adapter methods | LoRA, 4-bit QLoRA |
| Rank | 8, 16 |
| LoRA alpha / dropout | 16 / 0.1 |
| Maximum sequence length | 1,024 tokens |
| Batch size | 16 |
| Maximum epochs | 5 |
| Learning rate | 2 × 10⁻⁴ |
| Optimizer | AdamW, weight decay 0.01 |
| Scheduler | Linear, 10% warm-up |
| Gradient clipping | 1.0 |
| Early stopping | Validation macro F1, patience 1 |
| Seed in revised pipeline | 42 |

LoRA freezes the backbone and trains low-rank adapters plus the classifier. QLoRA loads the backbone in 4-bit NF4 with double quantization and FP16 computation, while training the adapters and classification head. The revised pipeline prepares the quantized model for k-bit training and uses a feature-extraction backbone rather than instantiating an unused language-model output head.

## Original experiments vs. revised implementation

- The original notebooks target module suffixes `c_attn` and `c_proj`. GPT-2 also names its MLP output projection `c_proj`, so the archived experiments include this MLP target. The revised default explicitly matches attention projections only. `--adapter-scope original` selects the broader set.
- All four archived runs completed five epochs and achieved their best recorded validation macro F1 at epoch 5. The revised code corrects the stopping condition to `stale >= patience` and restores the best validation checkpoint in both methods before held-out testing.
- The revised split cleaning, model wrapper, seed and checkpointing mean the original metrics should not be presented as results of the new code. No new training metrics are claimed.
- Exact model/dependency revisions and all hardware conditions of the archival runs are not fully frozen. Dependency files specify a recommended training stack, not an independently verified recreation of the original environment.

## Evaluation and resource measurement

Micro F1 equals accuracy for single-label multiclass classification. Macro F1 is the unweighted average of per-class F1 values, with undefined precision/recall set to zero. Confusion matrix rows are actual classes; columns are predicted classes. Row-normalized figures show percentages within each actual class. The original four numeric matrices are retained, and their totals, supports, accuracy, and macro F1 were checked against the logged results.

Training time and peak GPU memory report the original notebook timings and `torch.cuda.max_memory_allocated() / 1024**2`, respectively. The peak value is allocated PyTorch GPU memory, not total physical VRAM. Original reported parameter counts for 4-bit models may count packed storage rather than logical parameter elements; the reported totals should not be directly equated to unquantized totals or full model size.

The two ranks have the same alpha, so the adapter scaling also changes with rank. Each setting is represented by a single run; there is no uncertainty estimate or statistical significance test.

## Source provenance

The original course project provided an assignment PDF, an analysis report, two executed Jupyter notebooks, and a dataset archive. The archived metric and matrix tables are based on the recorded outputs of those notebooks. The token-length histogram is taken from page 3 of the provided report. The report reused one confusion-matrix image in two configurations; the repository instead generates each figure from its corresponding original numeric matrix. No raw poem texts or original course PDFs are included.

The repository makes the archived evidence inspectable without downloading the model or dataset; full GPU model training has not been re-executed during packaging.
