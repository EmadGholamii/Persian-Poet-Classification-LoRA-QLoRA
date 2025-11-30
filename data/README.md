# Dataset

The project uses a Ganjoor-derived Persian poetry classification dataset supplied for the university assignment. The raw corpus is not redistributed here; obtain the original course dataset through an authorized source. The general Ganjoor collection is available at [ganjoor.net](https://ganjoor.net/), but downloading an arbitrary collection does not recreate these exact splits.

Extract the supplied `Dataset.zip` locally and place its CSV files as follows:

```
data/
├── README.md
└── raw/
    ├── Train.csv
    ├── Val.csv
    └── Test.csv
```

Each CSV is UTF-8, comma-delimited, and has the columns:

- `text`: Persian poem text.
- `cat`: original category metadata (unused by the classifier).
- `poet`: author label (the target).

All splits contain 20 poet classes. Label IDs are assigned by alphabetically sorting the training labels; the archived mapping is in [class_labels.csv](../results/class_labels.csv).

| Split | Original rows | After missing-text removal | Clean policy |
|---|---:|---:|---:|
| Train | 10,000 | 9,997 | 9,976 |
| Validation | 5,000 | 5,000 | 4,974 |
| Test | 2,000 | 2,000 | 1,983 |

The original text normalization strips surrounding spaces, maps Arabic yeh and kaf to Persian forms, and replaces zero-width non-joiners with spaces. The clean policy additionally detects exact duplicates using Unicode NFC and collapsed whitespace, prioritizing training over validation over testing. Model input retains the original normalization.

Historical split sizes and metrics are preserved in the results directory; the cleaned splits are used by default for new experiments. See [dataset audit](../results/dataset_audit.csv), [split overlaps](../results/dataset_overlap.csv) and [class distribution](../results/class_distribution.csv).

Do not commit the raw data. The repository's `.gitignore` excludes it.
