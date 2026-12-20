# Network Intrusion Detection on UNSW-NB15

A semester-long project for **AI in Cybersecurity (NYU, Fall 2026)**. The task stays the same through four stages: read a network flow from the [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) dataset and decide whether it is an attack, and later also which kind of attack. Each stage replaces the detector from the stage before with a more capable one. The last stage turns it into a complete packet-analysis pipeline with firewall-policy checks and an automatic threat-intelligence (IOC) report.

| Stage | Folder | Detector | What it adds |
| --- | --- | --- | --- |
| 1 | [`01-rule-based-detector`](01-rule-based-detector) | Hand-written if-then-else rules | A working attack / normal detector |
| 2 | [`02-random-forest`](02-random-forest) | Random Forest (scikit-learn) | Thresholds learned from data, plus ten-class output |
| 3 | [`03-llm-fine-tuning`](03-llm-fine-tuning) | Fine-tuned language model (LFM2.5-350M + LoRA) | Reads the flow as text and answers in JSON |
| 4 | [`04-final-project`](04-final-project) | Policy rules + two numpy-only random forests + IOC generator | A full pipeline: ALLOW / DENY / DROP, attack category, and a STIX-like IOC report |

---

## Table of contents

1. [Repository layout](#repository-layout)
2. [The dataset](#the-dataset)
3. [Stage 1: hand-written rules](#stage-1-hand-written-rules)
4. [Stage 2: Random Forest](#stage-2-random-forest)
5. [Stage 3 (mid-term): fine-tuned language model](#stage-3-mid-term-fine-tuned-language-model)
6. [Stage 4 (final project): packet analysis pipeline](#stage-4-final-project-packet-analysis-pipeline)
7. [How the stages compare](#how-the-stages-compare)
8. [Setting up and running everything](#setting-up-and-running-everything)
9. [What is not in this repository, and why](#what-is-not-in-this-repository-and-why)
10. [How this repository was put on GitHub](#how-this-repository-was-put-on-github)
11. [Acknowledgements](#acknowledgements)

---

## Repository layout

```
UNSW-NB15-Intrusion-Detection/
├── README.md                     this file
├── .gitignore
├── data/                         put the dataset files here (not committed, see data/README.md)
├── 01-rule-based-detector/
│   └── practice01_ite.py            detectAttack(row) rules + evaluation
├── 02-random-forest/
│   ├── practice01_rf.py             exploration, experiments, final training, verification
│   ├── practice01.joblib            trained binary + ten-class models (8 MB, under the 12 MB limit)
│   ├── experiment_results.csv    every configuration tried, with its scores
│   └── requirements.txt
├── 03-llm-fine-tuning/
│   ├── build_dataset.py          merge, de-duplicate, split and rebalance UNSW-NB15 into chat examples
│   ├── make_eval_sample.py       per-class evaluation sample from the held-out split
│   ├── fix_gguf_template.py      patches the chat template inside the exported GGUF
│   ├── colab_pipeline.ipynb      end-to-end Colab notebook: data → Unsloth Studio → GGUF → evaluation
│   ├── data/stats.txt            class counts of the split used for the submitted model
│   └── Submission/
│       ├── prompter.py           turns one flow into the prompt and parses the model's JSON answer
│       └── practice01_report.md     mid-term write-up
└── 04-final-project/
    ├── policy.yaml               firewall policies (POL-1 … POL-4)
    ├── StudentTemplates/
    │   ├── main.py               pipeline runner (STUDENT CONFIG block edited)
    │   ├── warmUp.py             loads both models once
    │   ├── checkPolicy.py        policy check (ALLOW / DENY)
    │   ├── binaryClassification.py      attack or normal (PERMIT / DROP)
    │   ├── multiClassClassification.py  attack category
    │   ├── forestModel.py        numpy-only random-forest inference
    │   ├── generateIOCReport.py  writes ioc_report.json
    │   ├── benchmark.py          course-provided scoring helper
    │   ├── practice01_binaryClassification_rf.json       binary model (6.34 MB)
    │   ├── practice01_multiClassClassification_rf.json   category model (5.89 MB)
    │   ├── practice01_report.md     final written report (R.1–R.4)
    │   └── requirements.txt      numpy, pandas, PyYAML
    └── dev/
        ├── train_models.py       offline training + JSON export
        ├── build_test_sets.py    normal / attack / realistic / edge-case test sets
        ├── build_extra_test_sets.py   sets from the official partitions
        ├── build_unseen_test_sets.py  sets of flows never seen in training
        ├── measure_run.py        time, CPU and memory measurement
        ├── prepare_upload.py     builds the exact submission folders
        └── testsets/             the small hand-made edge-case files
```

The course required every submitted `.py` and model file to start with the student's ID. In this public copy that prefix is replaced by `practice01_`.

---

## The dataset

UNSW-NB15 was created by the Cyber Range Lab of UNSW Canberra. Each row is one network flow with 40+ features (duration, bytes and packets each way, TTLs, TCP timing, HTTP/FTP fields, connection counters) and two labels: `label` (0 = normal, 1 = attack) and `attack_cat` (Normal plus nine attack types: Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms).

Files used across the stages:

| File | Used in | Source |
| --- | --- | --- |
| `UNSW_NB15_balanced_30k.csv` | Stages 1–3 | Course-provided balanced 30,000-row sample |
| `UNSW_NB15_final_project_30k.csv` | Stage 4 | Course-provided 30,000-row sample with IPs and ports |
| `unsw_train.csv`, `unsw_test.csv` | Stages 3–4 | Official UNSW-NB15 training (175,341 rows) and testing (82,332 rows) partitions |
| `UNSW_Flow.parquet` | Stage 4 (optional unseen tests) | Full flow table (2,059,415 flows), Hugging Face mirror `rdpahalavan/UNSW-NB15` |

None of these are committed (see [below](#what-is-not-in-this-repository-and-why)). [`data/README.md`](data/README.md) says where each one goes.

---

## Stage 1: hand-written rules

**File:** [`01-rule-based-detector/practice01_ite.py`](01-rule-based-detector/practice01_ite.py)

**Goal:** write `detectAttack(row)`, which takes the features of one connection and returns `True` for an attack, using only if-then-else logic.

**What I did, step by step:**

1. Loaded the 30k balanced CSV and compared the feature distributions of attack rows against normal rows.
2. Looked for features where the two groups separate clearly: TTLs, packet counts in each direction, rates, loads and durations.
3. Wrote one rule per pattern I found, each with a comment explaining why. Three examples:
   - Source TTL above 200 with no packets coming back: one-sided scan or probe traffic.
   - Rate above 100,000 with a duration under a millisecond: flood traffic.
   - Very high source load with zero destination load: DoS or exfiltration.
4. Ran the built-in evaluator (`evaluateDetector`), which prints accuracy, precision, recall, F1 and the confusion counts, then adjusted the thresholds.

**Limitation:** every threshold is my own guess, and the detector can only say attack or normal.

---

## Stage 2: Random Forest

**File:** [`02-random-forest/practice01_rf.py`](02-random-forest/practice01_rf.py)

**Goal:** replace the hand-written rules with a learned model, save it to a file of 12 MB or less, and also predict the attack category.

A decision tree is a set of if-then-else rules too, but its thresholds come from the training data, and a forest averages many such trees. So this stage is stage 1 with the rule-writing automated. Because the model can hold far more rules than I could write, it also predicts which of the ten classes a flow belongs to.

**What I did, step by step:**

1. **Explore:** loaded the 30k CSV, dropped the non-features (`id`, `label`, `attack_cat`) and printed class counts and feature types.
2. **Preprocess:** one-hot encoded the text columns `proto`, `service` and `state` inside a scikit-learn `Pipeline` with a `ColumnTransformer`, set to ignore unknown values, so a protocol never seen in training does not crash the model.
3. **Experiment:** trained many configurations (depth, `max_features`, `min_samples_leaf`, number of trees, class weights) on a stratified split and saved every result to [`experiment_results.csv`](02-random-forest/experiment_results.csv).
4. **Handle class imbalance:** for the ten-class task, plain "balanced" weights pushed Normal rows into Fuzzers, so I used square-root-balanced weights, which keep rare classes alive without over-weighting them.
5. **Train the final models** with the best settings and save both pipelines in one `.joblib` file, checking that it stays under 12 MB.
6. **Verify:** reload the file in a fresh Python process, predict on raw rows, and confirm that unseen categorical values (`proto='never_seen_proto'`, `state='ZZZ'`) still work.

**Best results on the 30k course subset:**

| Task | Configuration | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| Attack or normal | depth 20, max_features 0.3 | 0.921 | 0.922 |
| Ten classes | sqrt-balanced weights, min_samples_leaf 2, max_features 0.5, depth 18, 80 trees | 0.805 | 0.608 |

**Limitation:** the forest treats every column as a separate number. `proto=tcp` and `proto=udp` are unrelated yes/no columns to it, and a protocol it has never seen becomes a row of zeros.

---

## Stage 3 (mid-term): fine-tuned language model

**Files:** [`03-llm-fine-tuning/`](03-llm-fine-tuning), full write-up in [`Submission/practice01_report.md`](03-llm-fine-tuning/Submission/practice01_report.md)

**Goal:** fine-tune a small language model so that it reads one flow written as text and answers with one JSON object, `{"label": ..., "type": ...}`.

The base model is `LiquidAI/LFM2.5-350M`, fine-tuned with LoRA (16-bit) in Unsloth Studio on a free Colab T4 GPU. Words like `smtp` or `FIN` already mean something to a language model before training starts, which the forest's one-hot columns could not offer.

**What I did, step by step:**

1. **Build a bigger, cleaner dataset** with [`build_dataset.py`](03-llm-fine-tuning/build_dataset.py):
   - merged the course 30k subset with the official training and testing partitions;
   - removed duplicates, which left 162,287 unique flows;
   - made a stratified 80/20 split *before* any rebalancing, so the 20% held-out set (32,457 rows) is never trained on and duplicated rare-class rows cannot leak into it;
   - rebalanced the training classes with a per-class cap and floor (rare classes such as Worms are repeated up to the floor; large classes are down-sampled to the cap). The submitted model used cap 2,500, Normal 6,000 and floor 800, giving 23,595 chat examples ([`data/stats.txt`](03-llm-fine-tuning/data/stats.txt)). The defaults currently in the script (4,000 / 8,000 / 1,200) are from a later, larger attempt.
2. **Design the prompt** in [`prompter.py`](03-llm-fine-tuning/Submission/prompter.py): each flow becomes `key=value` lines. I kept 35 of the 42 features and dropped random TCP sequence numbers and some redundant fields. Floats are rounded to 3 significant figures, because a language model reads numbers as digit tokens. Training and grading use the same code, so the text matches exactly.
3. **Fine-tune** in Unsloth Studio using [`colab_pipeline.ipynb`](03-llm-fine-tuning/colab_pipeline.ipynb): download the data, build `train.jsonl`, install Studio, choose the model and dataset, set the LoRA parameters and train.
4. **Export** the model to GGUF and fix its chat template with [`fix_gguf_template.py`](03-llm-fine-tuning/fix_gguf_template.py). Without the fix, the grader's `llama-cpp` call produced junk output.
5. **Evaluate** with the course's `model_report` tool on held-out rows. [`make_eval_sample.py`](03-llm-fine-tuning/make_eval_sample.py) builds a sample with up to 150 rows per class, because a random 300-row sample usually contains no Worms at all.

**Results on 500 held-out rows (0 unparseable answers):**

| Task | Accuracy | Macro F1 |
| --- | --- | --- |
| Attack or normal | 0.966 | 0.917 |
| Ten classes | 0.536 | 0.506 |

---

## Stage 4 (final project): packet analysis pipeline

**Folder:** [`04-final-project/`](04-final-project), full write-up in [`StudentTemplates/practice01_report.md`](04-final-project/StudentTemplates/practice01_report.md)

**Goal:** a complete packet-analysis pipeline. For every packet in a CSV it must:

- check it against firewall policies in [`policy.yaml`](04-final-project/policy.yaml) → **DENY** or allow;
- decide attack or normal → **DROP** or **PERMIT**;
- name the attack category (Normal, Generic, Exploits, Fuzzers, Reconnaissance, Analysis, Backdoor, Shellcode, Worms; DoS is not used in this project);
- write `ioc_report.json`, one STIX-like entry per DROP or DENY packet, with a severity and a written summary.

**Constraints:** Python 3.12, only the pinned packages, each model 12 MB or less with its preprocessing stored inside the model file, no training at run time, and no external services.

### How the pipeline works

`PIPELINE_ORDER = ["policy", "binary", "multiclass"]`, `SKIP_CLASSIFICATION_FOR_DENIED = True`, `RUN_WARM_UP = True`.

```
packets.csv ──► warmUp (load both models once)
            ──► checkPolicy ──► DENY? ──yes──► skip the classifiers, category = null
                                   │no
                                   ▼
                       binaryClassification (P(attack) ≥ 0.55 → DROP)
                                   │
                                   ▼
                   multiClassClassification (attacks only → 8 categories)
                                   │
                                   ▼
           predictions.csv + ioc_report.json + run_metadata.json
```

1. **Policy check: hand-written rules** ([`checkPolicy.py`](04-final-project/StudentTemplates/checkPolicy.py)). A packet is denied when `proto` equals the rule's transport (ignoring case) and `sport` or `dsport` is a listed port. Ports may be single values or ranges (`"6660-6669"`). `parse_port()` handles decimal, hex (`0x0015`, `0X15`), float text (`21.0`) and padded values (`" 110 "`). `-`, blanks and out-of-range values such as `0x20205321` count as "no port". A packet that breaks two rules gets `POL-1;POL-4`. The rules run as numpy masks. I used rules here rather than a model because the policy is an exact definition.
2. **Binary classification: random forest** ([`binaryClassification.py`](04-final-project/StudentTemplates/binaryClassification.py)). 20 trees, 41 features: 38 numeric columns plus `proto`, `state` and `service` as integer codes. A value never seen in training becomes −1 instead of crashing. IPs, timestamps and ports are left out on purpose, so the model cannot memorise hosts. The 0.55 threshold was chosen by 5-fold cross-validation, minimising 41.1 × false-positive rate + 18.9 × miss rate, because realistic traffic is about 87% normal.
3. **Multi-class classification: a second forest on top of the binary result** ([`multiClassClassification.py`](04-final-project/StudentTemplates/multiClassClassification.py)). It reads the binary decision from `context["stage_results"]`: packets called normal become `Normal`, and packets called attacks get one of 8 categories from a forest trained only on attack records. Confidence is `binary_confidence × P(category)`. As a result, the two classifiers can never disagree about PERMIT vs DROP.
4. **numpy-only inference** ([`forestModel.py`](04-final-project/StudentTemplates/forestModel.py)). The forests are trained offline with scikit-learn and exported to compact JSON (trees, feature list and text vocabularies), then walked with vectorised numpy. scikit-learn is not needed at run time, and the export matches scikit-learn's probabilities to within 4e-6.
5. **IOC report** ([`generateIOCReport.py`](04-final-project/StudentTemplates/generateIOCReport.py)). DENY entries name the policy and port, for example *"Denied by POL-2: Internet Relay Chat (IRC) is not allowed. TCP traffic to port 6667."* DROP entries are 20–80 words, built from a template using the packet's own record, in three parts: **facts** (protocol, IPs and ports, service, bytes and packets each way, duration, rate, internal/external direction), **"Likely impact:"** for the predicted category, and **"Next step:"**, which names the host to block or isolate. I used a template instead of an LLM because text-generation compute counted against efficiency.
6. **Conflict rule** (`resolve_conflict()` in `main.py`): the binary action wins, otherwise the multiclass action, otherwise PERMIT.

### Steps I followed

1. **Read the specification** and listed the grading: detection 60 points (normal / attack / realistic sets), IOC report 30, efficiency 10.
2. **Wrote the policy checker first**, then built [`dev/testsets/edge_cases.csv`](04-final-project/dev/testsets/edge_cases.csv) (29 tricky rows: hex, upper-case hex, float, padded and `-` ports, range edges, two policies at once, unknown protocol or state) and fixed every case.
3. **Trained the forests** with [`dev/train_models.py`](04-final-project/dev/train_models.py) on the course 30k CSV plus the official partitions (DoS removed, 271,320 rows, fixed seed). Training on the 30k CSV alone scored only about 56 / 60 in cross-validation.
4. **Exported the forests to JSON** and wrote the numpy runtime, checking that the probabilities match scikit-learn.
5. **Built test sets** with [`dev/build_test_sets.py`](04-final-project/dev/build_test_sets.py): normal (15,000), attack (15,000), realistic (10,000, 87% normal / 13% attack), small 1,000-row versions, empty and one-row files.
6. **Checked that the models generalise, not just memorise.** I retrained with every 30k feature vector removed from training (59.44 / 60), then built "unseen" sets from the full 2M-flow table, keeping only flows whose features never appear in training ([`dev/build_unseen_test_sets.py`](04-final-project/dev/build_unseen_test_sets.py)).
7. **Wrote the IOC report generator**, then rewrote the summaries twice as the course README was updated, so they cite per-record facts and use labelled "Likely impact:" and "Next step:" parts.
8. **Measured efficiency** with [`dev/measure_run.py`](04-final-project/dev/measure_run.py) and optimised: no scikit-learn import at run time, 20 trees per forest, policy as numpy masks, faster JSON writing, and skipping denied packets.
9. **Tried a larger model and rejected it.** Adding every raw attack flow raised unseen category accuracy only from 0.824 to 0.831, while the model grew from 5.9 MB to 8.4 MB.
10. **Packaged the submission** with [`dev/prepare_upload.py`](04-final-project/dev/prepare_upload.py), which builds the exact 12-file Web-Portal folder and 11-file Gradescope folder, then checked that a brand-new venv with only `requirements.txt` runs the grading command.

### Results

**Detection (`benchmark.py`):**

| Test sets | normal | attack | realistic | estimate |
|---|---:|---:|---:|---:|
| course | 0.9994 | 0.9981 | 0.9994 | 59.94 / 60 |
| extra (official partitions) | 0.9976 | 0.9962 | 0.9973 | 59.83 / 60 |
| unseen (never in training) | 0.9973 | 0.9898 | 0.9955 | 59.67 / 60 |

**Per task, realistic set:** policy accuracy 1.0000, binary accuracy 0.9994 (Normal F1 0.9997, Attack F1 0.9977), multi-class accuracy 0.9872.

**Attack categories, course attack set:** accuracy 0.9075, macro F1 0.8076. Generic .983, Exploits .900, Fuzzers .952, Reconnaissance .909, Shellcode .998, Worms .983, Analysis .330, Backdoor .407.

Analysis and Backdoor score low because about 42% of their rows have exactly the same features as rows labelled with other categories, so no model can separate them.

**IOC format check:** every entry is valid on every set (for example 14,971 of 14,971 on the attack set), and all edge cases are correct.

**Efficiency** (one CPU core, no GPU):

| Input | Wall time | Peak memory |
|---|---:|---:|
| 1,000 packets | 0.97 s | 88 MB |
| 10,000 packets | 1.1 s | 136 MB |
| 120,000 packets | 6.7 s | 465 MB |

---

## How the stages compare

| | Stage 1 rules | Stage 2 forest | Stage 3 language model | Stage 4 pipeline |
| --- | --- | --- | --- | --- |
| Decision logic from | Written by me | 30k flows | ~23,600 rebalanced flows | 271k flows + exact policy rules |
| Output | Attack / normal | Attack / normal + type | JSON label + type | ALLOW/DENY, PERMIT/DROP, category, IOC report |
| Text fields | Not used | One-hot columns | Read as words | Integer codes from a stored vocabulary |
| Size | A few KB | < 12 MB | 679 MB | 6.34 MB + 5.89 MB |
| Runtime needs | Python | scikit-learn | llama-cpp | numpy, pandas, PyYAML |

Binary detection improved at every stage. The ten-class problem is limited by the data itself: DoS/Exploits and Analysis/Backdoor share many identical feature vectors, and Worms has only 171 unique rows out of 162,287.

---

## Setting up and running everything

### 1. Get the code

```bash
git clone https://github.com/<your-username>/UNSW-NB15-Intrusion-Detection.git
cd UNSW-NB15-Intrusion-Detection
```

### 2. Put the data in place

See [`data/README.md`](data/README.md). In short:

- copy `UNSW_NB15_balanced_30k.csv` next to the scripts in `01-rule-based-detector/` and `02-random-forest/`;
- copy `UNSW_NB15_final_project_30k.csv` into `04-final-project/`;
- for retraining in stage 4, put `unsw_train.csv` and `unsw_test.csv` (and optionally `UNSW_Flow.parquet`) in `data/`.

### 3. Stage 1

Plain Python, no packages needed:

```bash
cd 01-rule-based-detector
python practice01_ite.py
```

### 4. Stage 2

```bash
cd 02-random-forest
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python practice01_rf.py             # full run with all experiments
python practice01_rf.py --skip-exp  # train and verify only
```

The script writes `randomForestModel.joblib`. The submitted copy is saved here as `practice01.joblib`.

### 5. Stage 3

Open [`03-llm-fine-tuning/colab_pipeline.ipynb`](03-llm-fine-tuning/colab_pipeline.ipynb) in Google Colab, choose a **T4 GPU** runtime and run the cells from top to bottom. The notebook downloads the course grader files and the UNSW-NB15 partitions, asks you to upload `prompter.py` and `build_dataset.py`, builds the data, starts Unsloth Studio for training, collects the GGUF file and scores it.

`build_dataset.py` imports `csv_reader` from the course's `model_report` tool, which the notebook downloads; that tool is not stored in this repository.

### 6. Stage 4

Python **3.12** is required.

```bash
cd 04-final-project
python3.12 -m venv venv312
# Windows: venv312\Scripts\activate    macOS/Linux: source venv312/bin/activate
pip install -r StudentTemplates/requirements.txt
pip install scikit-learn==1.9.1      # only needed to retrain
python dev/build_test_sets.py        # needs UNSW_NB15_final_project_30k.csv in this folder
cd StudentTemplates
```

Run the pipeline exactly as the grader does:

```bash
python main.py --input ../dev/testsets/realistic.csv --policies ../policy.yaml --output ../dev/runs/myRun
```

The output folder gets `predictions.csv`, `ioc_report.json` and `run_metadata.json`.

Other checks, all run from `StudentTemplates/`:

```bash
# detection score on all three sets
python benchmark.py --normal ../dev/testsets/normal.csv --attack ../dev/testsets/attack.csv --realistic ../dev/testsets/realistic.csv --policies ../policy.yaml --output ../dev/runs/benchmarkRun

# each task on its own (accuracy, precision, recall, F1)
python checkPolicy.py --input ../dev/testsets/realistic.csv --policies ../policy.yaml
python binaryClassification.py --input ../dev/testsets/realistic.csv --policies ../policy.yaml
python multiClassClassification.py --input ../dev/testsets/realistic.csv --policies ../policy.yaml

# IOC report format check (every line should read "N of N correct")
python generateIOCReport.py --input ../dev/testsets/edge_cases.csv --policies ../policy.yaml --output ../dev/runs/reportCheck

# time, CPU and memory
python ../dev/measure_run.py --input ../dev/testsets/realistic.csv --policies ../policy.yaml --output ../dev/runs/perf
```

Optional, run from `04-final-project/`:

```bash
python dev/train_models.py                  # retrain both models (fixed seed, about 10 s)
python dev/train_models.py --course-only    # retrain on the 30k CSV only
python dev/build_extra_test_sets.py         # sets from the official partitions
python dev/build_unseen_test_sets.py        # unseen sets (needs pyarrow and data/UNSW_Flow.parquet)
python dev/prepare_upload.py                # rebuild the submission folders
```

---

## What is not in this repository, and why

| Left out | Reason |
| --- | --- |
| All dataset CSV / parquet files | Course-provided or third-party data; they are large and can be downloaded again |
| Stage 3 model `practice01.gguf` (679 MB) and `Submission.zip` | Larger than GitHub's 100 MB file limit |
| Stage 3 generated training data (`data/train.*`, `heldout_test.csv`) | Rebuilt by `build_dataset.py` |
| Generated stage 4 test sets and `dev/runs/` outputs | Rebuilt by the `dev/build_*` scripts and by running the pipeline |
| `upload_webportal/`, `upload_gradescope/` | Copies of files that are already here, built by `prepare_upload.py` |
| `token.txt` files | Private course submission tokens |
| Course handout READMEs, the Unsloth Studio notebook, the `model_report` tool | Course material, not my work |
| `venv312/`, `.venv/`, the bundled Python, `__pycache__/` | Local environments |

All of these are listed in [`.gitignore`](.gitignore), so they cannot be committed by accident.

---

## How this repository was put on GitHub

These are the steps I used to turn the four assignment folders into this repository.

1. **Created a new, empty project folder** (`UNSW-NB15-Intrusion-Detection`) instead of uploading the old assignment folders, which were full of virtual environments, large data and course files.
2. **Copied in only my own work**, one folder per stage (`01-` … `04-`), keeping the file names each assignment required.
3. **Fixed paths.** The stage 4 `dev/` scripts used to point at the stage 3 folder for the official partitions. They now read from the repository's own `data/` folder.
4. **Added `.gitignore`** for data, models over 100 MB, tokens, environments and generated outputs.
5. **Checked for secrets and personal paths** before the first commit (no tokens, API keys or absolute local paths are left).
6. **Created the Git repository and the first commit:**

   ```bash
   git init
   git branch -M main
   git add .
   git status            # check that no data, token or venv file is listed
   git commit -m "Initial commit: UNSW-NB15 intrusion detection, stages 1-4"
   ```

7. **Created an empty repository on GitHub** (New repository → name `UNSW-NB15-Intrusion-Detection` → no README, no .gitignore, so it stays empty), then connected and pushed:

   ```bash
   git remote add origin https://github.com/<your-username>/UNSW-NB15-Intrusion-Detection.git
   git push -u origin main
   ```

   With GitHub Desktop: File → Add local repository → choose this folder → Publish repository.

---

## Acknowledgements

- **Dataset:** N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems", *Military Communications and Information Systems Conference (MilCIS)*, 2015.
- **Course:** AI in Cybersecurity, NYU, Fall 2026, which provided the assignment specifications, the 30k dataset subsets, the template files and the grading tools.
- **Tools:** scikit-learn, numpy, pandas, PyYAML, Unsloth Studio, llama.cpp, Google Colab, and `LiquidAI/LFM2.5-350M`.
