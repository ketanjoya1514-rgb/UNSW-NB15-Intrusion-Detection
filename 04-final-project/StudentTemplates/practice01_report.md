# Final Project Report: Packet Analysis Pipeline

## R.1 Pipeline design

I set `PIPELINE_ORDER = ["policy", "binary", "multiclass"]`.

Policy goes first because a DENY beats anything the classifiers say and the check is cheap, so denied packets never cost model time. Binary comes second because it decides PERMIT or DROP. Multiclass comes last because I built it on top of the binary answer.

**How I used `context["stage_results"]`.** Only multiclass reads earlier results: `binary_pred` and `binary_confidence` from `context["stage_results"]["binary"]`. A packet the binary model calls normal is labelled `Normal` (PERMIT) without running the category model. A packet it calls an attack goes to a second forest, trained only on attack records, which picks one of 8 categories; the confidence is `binary_confidence × P(category)`. As a result, the two classifiers can never disagree about PERMIT vs DROP, and the category model only has to tell attack types apart, which is easier than "Normal + 8 attacks". If the binary results are missing (the module run on its own), it runs the binary model itself.

**`SKIP_CLASSIFICATION_FOR_DENIED = True`.** A denied packet ends up as DENY no matter what, and the README wants `category` to be `null` on deny entries anyway, so classifying it would be wasted work. On my realistic test set this skips 726 of the 10,000 packets in both classifiers.

I also set `RUN_WARM_UP = True`, so `warmUp.py` loads both model files into the context once, before the stages run.

## R.2 Approach for each task

### Policy checking: hand-written rules

`checkPolicy.py` reads `policy.yaml` with PyYAML and turns each entry into a rule: its id, description, transports and port ranges. A packet breaks a rule when its `proto` matches the transport (ignoring case) and its `sport` or `dsport` is one of the rule's ports. If a packet breaks more than one rule, I join the ids with `;` (for example `POL-1;POL-4`), and each one gets a reason such as `POL-2: Internet Relay Chat (IRC) is not allowed (tcp to port 6667)`.

The port quirks are handled in `parse_port()`. Decimal, hexadecimal (`0x0015`, `0X15`), float text (`21.0`) and padded values (`" 110 "`) become integers. A `-`, a blank, text, or anything that is not a whole number from 0 to 65535 after conversion (such as `0x20205321` or `70000`) becomes "no port" and never matches. Rule ports can be single ports or ranges like `6660-6669`. Each distinct port string is parsed once, and the rules run as numpy masks.

I used rules because the policy is an exact definition: a model could only approximate it.

### Binary classification: random forest

`binaryClassification.py` uses a 20-tree random forest that I trained with scikit-learn and exported to `practice01_binaryClassification_rf.json` (6.34 MB). A packet is called an attack (DROP) when P(attack) ≥ 0.55.

**Features (41):** 38 numeric UNSW-NB15 columns, plus `proto`, `state` and `service` turned into integer codes. The numeric ones cover sizes and counts (`dur`, `sbytes`, `dbytes`, `Spkts`, `Dpkts`, `Sload`, `Dload`), TTL and loss (`sttl`, `dttl`, `sloss`), TCP timing (`tcprtt`, `synack`, `ackdat`, `Sjit`, `Sintpkt`), the HTTP and FTP fields, and all the `ct_*` connection counters.

I left some columns out on purpose. `srcip`, `dstip`, `timestamp` and `Stime`/`Ltime` were re-mapped by the course, so they carry no real signal and would only let the model memorise hosts. `sport` and `dsport` are missing from the official partitions I trained on, and the policy check already uses the ports.

**Data quirks:** a numeric cell that is blank or not a number becomes 0. The text columns are lower-cased and stripped, then mapped with the vocabulary saved inside the model file. A value the model never saw, such as a new protocol, becomes −1 instead of crashing the run.

**Training data:** the course 30k CSV plus the official UNSW-NB15 training and testing partitions, with DoS rows removed because DoS is not a category in this project. That gave 271,320 rows. I trained offline with `dev/train_models.py` and a fixed seed.

**Choosing the threshold.** I picked 0.55 with 5-fold cross-validation, minimising a cost of 41.1 × false-positive rate + 18.9 × miss rate. I chose those weights because realistic traffic is about 87% normal, so in that mix a false alarm on normal traffic hurts the score more than a missed attack.

I chose a random forest because it handles mixed numeric and categorical features without scaling, copes with the very skewed byte and rate values in UNSW-NB15, and is fast to run.

`forestModel.py` walks the exported trees with numpy alone, so scikit-learn is not needed at run time. Each model file carries its own preprocessing (feature list and text vocabularies). `train_models.py` checks that the exported model gives the same probabilities as scikit-learn, to within 4e-6.

### Multi-class classification: random forest on top of the binary result

`multiClassClassification.py` uses the binary result as described in R.1. The second forest, `practice01_multiClassClassification_rf.json` (5.89 MB), was trained only on attack records (8 classes, no DoS), with the same 41 features and the same quirk handling. I also map the label spelling `Backdoors` to `Backdoor`.

I chose two steps over one 9-class model because it guarantees agreement with the binary decision and keeps all the PERMIT/DROP tuning in one place.

### IOC report: hand-written template

`generateIOCReport.py` writes `ioc_report.json`, with one entry per DROP or DENY packet in the README's STIX-like format.

- Ports are integers from 0 to 65535 (hex converted), or `"-"` when the column is `-` or not a valid port.
- Severity follows the README table.
- `category` is always `null` on deny entries.
- Deny summaries are short and name the policy and the matched port, for example `Denied by POL-2: Internet Relay Chat (IRC) is not allowed. TCP traffic to port 6667.`

Drop summaries come from a template, stay within 20–80 words, and follow the three parts the README grades equally:

1. **Facts** from the packet's own record: protocol, source and destination IP and port, service, packets and bytes sent and returned (or "no reply"), duration, send rate (`Sload`), and whether the flow comes from or goes to an internal (RFC 1918) host.
2. **"Likely impact:"** chosen for the predicted category, in the README's terms: code execution or unauthorized access for Exploits, data disclosure for Generic, denial of service for Fuzzers, mapping the network for Reconnaissance and Analysis, unauthorized remote access for Backdoor, code execution for Shellcode, and spreading to other hosts for Worms.
3. **"Next step:"** a concrete action that names the host to block or isolate, never just a description of the packet.

One real example from my attack set:

> Dropped as Worms (attack probability 1.00): a TCP flow from 192.0.2.145:36574 to 172.16.1.247:80 (http), 46 packets/2,314 bytes sent and 236 packets/308,456 bytes returned in 4.235 s (4,277 bit/s), from an external source to an internal host. Likely impact: spreading to other hosts, as the worm could infect 172.16.1.247 and move on from it. Next step: isolate 192.0.2.145 and scan 172.16.1.247 and nearby hosts for infection.

Only the first 80 words are read, so if a summary would go over 80, the template first drops the attack probability and then the rate, rather than cutting off the impact or the next step.

I used a template instead of an LLM because the README counts text-generation compute against efficiency, and an LLM would add seconds per thousand packets plus a large model file. The template still gives every packet its own summary, because all the numbers come from that packet's record.

## R.3 Conflict rule and test data

**My conflict rule.** `resolve_conflict()` returns the binary action if it is PERMIT or DROP, otherwise the multiclass action, otherwise PERMIT: the binary classifier wins, as my `CONFLICT_RULE_DESCRIPTION` says. Since multiclass reuses the binary decision, the two actions are always equal in practice, so the rule only matters if one classifier skipped a packet. Binary wins because it is the model I trained and tuned (threshold 0.55) for the PERMIT/DROP question; the category model's job is naming the attack for the IOC report.

**My test sets.** I built these with `dev/build_test_sets.py` from the course file `UNSW_NB15_final_project_30k.csv`:

| Set | What is in it | Packets |
|---|---|---:|
| normal | every `Label 0` record | 15,000 |
| attack | every `Label 1` record | 15,000 |
| realistic | 8,700 normal + 1,300 attack, shuffled (87% / 13%, the normal share in the full UNSW-NB15 data) | 10,000 |
| edge cases | real rows with hex, upper-case hex, float, padded and `-` ports, range edges, two policies at once, upper-case `TCP`, blank cells, unknown proto/state/service, `Backdoors` | 29 |
| invalid ports | `0x20205321`, `70000`, hex `0x1a0b` (= 6667) | 6 |
| empty and one-row | header only, and a single packet | 0 and 1 |

The course rows also appear in my training data, so these scores are in-sample. To get an honest picture I built two more groups of 10,000-packet sets (normal / attack / realistic, 87/13):

- **extra** sets from the official partitions, which have a Generic-heavy attack mix;
- **unseen** sets from the full UNSW-NB15 flow table (2,059,415 flows with real IPs and ports), keeping only flows whose feature vector never appears in my training data. About 3% of their ports are written in hex, and missing ports appear as `-`.

**`benchmark.py` results:**

| Test sets | normal | attack | realistic | estimate |
|---|---:|---:|---:|---:|
| course | 0.9994 | 0.9981 | 0.9994 | 59.94 / 60 |
| extra (partitions) | 0.9976 | 0.9962 | 0.9973 | 59.83 / 60 |
| unseen (never in training) | 0.9973 | 0.9898 | 0.9955 | 59.67 / 60 |

Per-task scores from running each module on its own:

- **Realistic set:** policy accuracy 1.0, binary 0.9994 (Normal F1 0.9997, Attack F1 0.9977), multiclass accuracy 0.9872.
- **Course attack set:** multiclass accuracy 0.9075, macro F1 0.8076. Per-category F1: Generic .983, Exploits .900, Fuzzers .952, Reconnaissance .909, Shellcode .998, Worms .983, but only Analysis .330 and Backdoor .407.
- **Unseen attack set:** multiclass accuracy 0.8239, macro F1 0.6630.
- **IOC format check:** every entry is valid and matches my predictions on every set (for example 1,916 / 1,916 on realistic and 14,971 / 14,971 on attack), and all edge cases are correct.

**What the numbers told me, and what I changed:**

1. Training on the 30k CSV alone scored about 56 / 60 in cross-validation. Adding the official UNSW-NB15 partitions raised detection a lot, so I kept them.
2. The course score is in-sample, so I retrained with every 30k feature vector removed from training. It still scored 59.44 / 60, and the unseen sets gave 59.67 / 60. That told me the models generalise and are not just memorising.
3. Analysis and Backdoor are my weak categories, so I checked whether the model was to blame. About 20% of the unseen attack flows appear in UNSW-NB15 with more than one category label, so even a perfect model could only reach about 0.847 category accuracy there. I tried retraining with every raw attack flow added. Category accuracy only went from 0.824 to 0.831, while the category model grew from 5.9 MB to 8.4 MB and detection did not change, so I kept the smaller model.
4. My first summaries were valid but generic. After the README update, I rewrote them to cite each record's bytes, packets, duration, rate, service and direction, plus impact and next step. When the README then said the three parts are graded equally and that describing the packet is not a next step, I labelled the parts "Likely impact:" and "Next step:", used its impact terms, and changed the Reconnaissance advice from "watch the source" to a firewall block. On the realistic set the drop summaries are now 60–73 words (mean 66), all 1,190 are different, and every one has both labelled parts within the first 80 words.

## R.4 Accuracy versus efficiency

I aimed for close to maximum accuracy with a small, CPU-only runtime. Most of the run time is Python and pandas starting up, so I focused on model size and dependencies rather than shaving milliseconds.

**What I measured** (`dev/measure_run.py` on one CPU core, plus the stage timings in `run_metadata.json`):

| Input | Wall time | Peak memory |
|---|---:|---:|
| 1,000 packets | 0.97 s | 88 MB |
| 10,000 packets (realistic) | 1.1 s | 136 MB |
| 120,000 packets | 6.7 s | 465 MB |

`run_metadata.json` for the realistic run: warm-up (loading the models) 0.046 s, policy 0.035 s, binary 0.071 s, multiclass 0.020 s, IOC report 0.057 s, total 0.589 s.

**What I changed because of these measurements:**

- **No scikit-learn at run time.** Importing it costs far more than the 0.07 s the binary stage needs. I export the trees to compact JSON and walk them with vectorised numpy in `forestModel.py`, all rows at once, so `requirements.txt` holds only numpy, pandas and PyYAML and model loading stays under 0.1 s.
- **20 trees, not hundreds.** File size grows with the number of trees (the binary forest has about 430,000 nodes). With 20 trees both models fit under the 12 MB limit (6.34 MB and 5.89 MB), and detection is already above 0.99 on every set.
- **Policy as numpy masks**, with each distinct port string parsed once, instead of a Python loop over every packet.
- **Writing the IOC report.** My first version used `json.dump(indent=2)`, which was slow on 15,000 entries, so I switched to `json.dumps` per entry with one entry per line. The summaries are plain string formatting with no model, which keeps the IOC step small (0.06 s for 1,916 entries on the realistic set).
- **Skipping denied packets** saves classifying about 7% of packets on the realistic set.

**What I gave up:**

- *Accuracy for size:* adding every raw attack flow gained under one point of category accuracy (0.824 → 0.831 on unseen attacks) for a 40% bigger file, so I accepted the weaker Analysis and Backdoor F1.
- *Recall for precision:* the 0.55 threshold misses a few more attacks in exchange for fewer false alarms on normal traffic, which makes up most of realistic traffic.
- *Richer wording for speed:* an LLM could write more varied summaries, but the template cites the same record facts for a tiny fraction of the cost.
