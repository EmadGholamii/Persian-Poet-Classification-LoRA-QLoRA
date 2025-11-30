# Persian Poet Classification with LoRA and QLoRA

A university NLP project on identifying the author of Persian poetry from 20 poet classes. The project compares parameter-efficient fine-tuning of the pretrained Persian GPT-2 model (`HooshvareLab/gpt2-fa`) with standard LoRA and 4-bit QLoRA at ranks 8 and 16.

## Results from the original experiments

| Method | Rank | Test macro F1 | Test accuracy / micro F1 | Train time (min) | Peak allocated GPU memory (GiB) |
|---|---:|---:|---:|---:|---:|
| LoRA | 8 | **82.66%** | 89.95% | 86.70 | 13.17 |
| LoRA | 16 | 82.14% | 90.00% | 86.81 | 13.20 |
| QLoRA | 8 | 82.29% | 89.65% | 81.84 | 13.05 |
| QLoRA | 16 | 81.88% | **90.15%** | 81.89 | 13.12 |

![Comparison of archived classification performance, training time and allocated GPU memory](results/figures/experimental_comparison.png)

LoRA rank 8 has the highest macro F1, whereas QLoRA rank 16 has the highest accuracy. The QLoRA runs took about 5.6% less training time and reported slightly lower peak allocated GPU memory than the same-rank LoRA runs. These are single-run observations, not statistical or hardware-independent conclusions. Macro F1 is particularly informative because the poet classes are imbalanced.

**Result provenance.** These values come from the original executed notebooks, not a new training run. The four archived confusion matrices have been reconstructed from the original numeric outputs and checked against the reported F1 and accuracy. New runs use improved split cleaning, explicit attention-only adapter targets and consistent checkpoint selection by default. They must not be treated as reproducing the historical results exactly. See [methodology and limitations](docs/methodology.md).

## Repository structure

```
.
├── data/                  # Dataset setup instructions only
├── docs/                  # Methodology and limitations
├── notebooks/             # Analysis, LoRA, QLoRA and comparison
├── results/               # Original metrics, matrices and plots
├── src/                   # Shared data, model, training and inference code
├── tests/                 # Data, metrics and archive validation
├── requirements-analysis.txt
├── requirements.txt
├── requirements-qlora.txt
└── .gitignore
```

## Explore the results (no GPU or dataset required)

Python 3.10 or 3.11 is recommended. From the repository root:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-analysis.txt
jupyter lab
```

Open the notebooks in order:

1. [Data analysis](notebooks/01_data_analysis.ipynb) — split audit, class imbalance and token lengths.
2. [LoRA fine-tuning](notebooks/02_lora_finetuning.ipynb) — rank-8/16 experiments and opt-in training.
3. [QLoRA fine-tuning](notebooks/03_qlora_finetuning.ipynb) — 4-bit experiments and opt-in training.
4. [Results comparison](notebooks/04_results_comparison.ipynb) — aggregate and class-level results.

The default notebook cells read archived tables and plots locally. Training and model downloads are opt-in.

## Train a new model

1. Obtain the original Ganjoor-derived course dataset and follow the [dataset instructions](data/README.md).
2. Install the training dependencies. For QLoRA, use a supported NVIDIA CUDA GPU and an appropriate CUDA-enabled PyTorch build.

```bash
python -m pip install -r requirements.txt
# For QLoRA, also install:
python -m pip install -r requirements-qlora.txt
```

3. Run any or all four configurations from the repository root:

```bash
python -m src.training --method lora --rank 8
python -m src.training --method lora --rank 16
python -m src.training --method qlora --rank 8
python -m src.training --method qlora --rank 16
```

The commands download the pretrained model/tokenizer if not cached; access is required. A lengthy GPU training run is expected. If GPU memory is insufficient, lower `--batch-size` or `--max-length`, and document the change. Fresh metrics, checkpoint, class results and confusion matrix are written under `runs/`, never over the archive. Use a fresh `--output-dir` when repeating an experiment. For the original broader target scope and historical split composition, set `--adapter-scope original --split-policy historical`; other implementation improvements remain in effect.

For inference from a newly trained local checkpoint:

```bash
python -m src.inference --run runs/lora_r8_attention_clean --text "متن نمونه" --top-k 3
```

## Validation

```bash
python -m unittest discover -s tests -v
```

The dataset audit, exported metrics, confusion matrices, and default notebook cells were checked during repository preparation. Full model training was not rerun; the training dependency stack and GPU execution still require validation in the target environment.

The raw dataset, trained model weights, and original course report are intentionally not distributed in this repository. Aggregate results and documentation are included instead.
