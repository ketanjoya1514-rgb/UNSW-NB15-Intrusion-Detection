# Data

No dataset files are committed. Put them here, or next to the scripts as listed below, before running.

| File | Where it goes | Used by |
| --- | --- | --- |
| `UNSW_NB15_balanced_30k.csv` (course-provided) | `01-rule-based-detector/` and `02-random-forest/` | Stages 1 and 2 |
| `UNSW_NB15_final_project_30k.csv` (course-provided) | `04-final-project/` | Stage 4 test sets and training |
| `unsw_train.csv`, `unsw_test.csv` (official UNSW-NB15 training and testing partitions) | `data/` (this folder) | Stage 4 `dev/train_models.py`, `dev/build_extra_test_sets.py` |
| `UNSW_Flow.parquet` (full flow table, Hugging Face mirror `rdpahalavan/UNSW-NB15`, `Network-Flows/UNSW_Flow.parquet`) | `data/` (this folder) | Optional: `dev/build_unseen_test_sets.py`, `dev/train_models.py --raw-normal-rows` |

Stage 3 downloads its own data inside `colab_pipeline.ipynb`.

The official partitions are available from the [UNSW-NB15 project page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) and from mirrors on Hugging Face and Kaggle.
