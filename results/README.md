# Archived results

All historical performance values originate in the two supplied, executed notebooks, not a fresh training experiment. Aggregate data audits were computed from the supplied CSVs without redistributing poem text.

| File | Contents |
|---|---|
| [metrics.csv](metrics.csv) | Four configurations, reported test/validation metrics, parameter counts and resource measurements |
| [training_history.csv](training_history.csv) | Twenty epoch records |
| [class_metrics.csv](class_metrics.csv) | Precision, recall, F1 and support for each of 20 classes per configuration |
| [confusion_matrices.csv](confusion_matrices.csv) | Four complete 20 × 20 matrices (long format) |
| [class_labels.csv](class_labels.csv) | Class ID to original Persian poet name |
| [class_distribution.csv](class_distribution.csv) | Raw, historical and clean class counts by split |
| [dataset_audit.csv](dataset_audit.csv) | Split row counts and duplicates |
| [dataset_overlap.csv](dataset_overlap.csv) | Exact normalized shared texts by split pair |
| [token_length_summary.csv](token_length_summary.csv) | Historical training token-length statistics |
| [figures/](figures/) | Generated charts and the original token-length histogram |

F1 and accuracy are recorded as fractions in the CSV files, and resource measurements use seconds and MiB. Training history values and headline F1 are rounded as logged. Per-class metrics and macro precision/recall are computed from the numeric matrices; zero-support/zero-prediction denominators are handled as zero.

New runs belong under the ignored `runs/` directory. See [methodology](../docs/methodology.md) for the differences between historical and revised experiments.
