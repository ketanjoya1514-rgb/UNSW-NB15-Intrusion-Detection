# Fine-Tuning LFM2.5-350M for UNSW-NB15 Flow Classification

**Base model:** `LiquidAI/LFM2.5-350M` · **Method:** LoRA (16-bit) in Unsloth Studio on a Colab T4

## Summary of what I built

- **Data:** the course 30k subset plus the full UNSW-NB15 training (175,341 rows) and testing (82,332 rows) partitions, merged and de-duplicated to 162,287 unique flows (`build_dataset.py`).
- **Split:** 80/20, stratified on `attack_cat`, seed 42, made *before* any rebalancing. The 20% (32,457 rows, including 34 Worms) was never trained on.
- **Training set:** 23,595 rebalanced chat examples, rendered by the same `prompter.py` the grader uses.
- **Training:** LoRA rank 16 / alpha 16, dropout 0, on all linear projections (q, k, v, o, gate, up, down). Learning rate 2e-4, 40 warmup steps, 740 steps at an effective batch of 32 (8 per device × 4 gradient accumulation), which is one epoch over 23,595 rows. Context 1024, seed 42. Loss fell from about 1.7 to 0.13 within the first 73 steps; the run took about 30 minutes. Studio's run preview first said "1 step", and my first fix gave 2,950 steps × 32 ≈ four epochs; I set 740 so that the duplicated Worms rows were seen once per copy, not four times.
- **Export:** GGUF, F16, full model merged. The export needed one repair before `model_report` could use it (see 3.5).
- **Local result** (`model_report`, 500 held-out rows, 0/500 parse failures): binary accuracy **0.966**, binary macro F1 **0.917**; multi-class accuracy **0.536**, macro F1 **0.506**.

## 3.1 Dataset Balancing Strategy

I did not use either extreme. A 50/50 normal/attack set says nothing about the ten-way problem, and a real-world skew would leave Worms (0.11% of my de-duplicated rows: 171 of 162,287) statistically invisible. I balanced per class instead, with a cap and a floor:

| Class | Unique train rows | Rows after rebalancing |
|---|---:|---:|
| Normal | 68,211 | 6,000 (capped) |
| Exploits, Fuzzers, Reconnaissance, Generic, DoS | 4,400–21,947 | 2,500 each (capped) |
| Analysis | 1,626 | 1,626 |
| Backdoor | 1,504 | 1,504 |
| Shellcode | 1,165 | 1,165 |
| Worms | 137 | 800 (floor: each row repeated ~5.8×) |

Normal is deliberately the largest class (25% of training rows) so the model keeps the prior that a flow is usually benign, but it is nowhere near the 53% it holds in my unique rows, or the 99%+ it holds on a real wire. I chose repetition over synthetic rows: SMOTE-style interpolation between two Worms flows produces packet counts and TTLs that may never occur on a network, and a language model would learn those as real.

The trade-offs showed up in my numbers. Because 75% of training rows are attacks, the model leans towards calling things attacks: on the held-out sample, normal recall was 0.845, and 7 of the 9 missed Normal flows were labelled **Fuzzers**. On a real wire where almost everything is benign, that becomes a stream of false positives, which is exactly the "misrepresenting actual risk" cost of balancing. The opposite cost appeared first: my initial build from the 30k file alone gave Worms only **21** unique training rows, which would have meant repeating each one ~38 times to reach the floor. That is memorisation, not learning, so I pulled in the full public partitions before training.

Adding data also changed what "held-out" means. My split is representative of *these public partitions*, not of the grader's hidden set or a production network, and my local evaluation file (below) is class-balanced on purpose, so its accuracy is not a traffic-weighted number.

## 3.2 The "All Normal" Majority Blindness

On my 500-row evaluation sample (58 Normal, 442 attacks across nine types), a model that answered `{"label": "normal", "type": "Normal"}` every time would score 0.116 binary accuracy here, but on a wire with 1% attacks it would score 0.99. Its multi-class macro F1 would be about **0.02**: the Normal class gets precision 0.116 and recall 1.0 (F1 ≈ 0.21), the other nine classes get 0, and the average is taken over all ten. Every Worms and Backdoor flow would pass silently.

Three things in my pipeline stop the model from learning that strategy:

1. **Per-class caps and floors** (3.1), so no class dominates the loss. Normal is at most 6,000 of 23,595 rows.
2. **A split made before rebalancing,** stratified so every class, including all 34 held-out Worms, appears on the test side. Duplicated Worms rows can never leak into the evaluation.
3. **Evaluating on macro F1 and per-class rows, not accuracy.** I built `heldout_eval_1384.csv` with up to 150 held-out rows per class (`make_eval_sample.py`), because a random 300-row sample of the held-out set usually contains no Worms at all.

What the per-class rows told me: the model is not blind, but it is weak on the rare and overlapping classes. **Worms F1 0.22** (2 of 14 caught; 5 called Exploits), **DoS F1 0.19** (15 called Exploits, 10 Backdoor, 10 Reconnaissance), Analysis 0.36 and Backdoor 0.41 (they swap with each other: 26 Analysis flows were called Backdoor and 16 Backdoor flows were called Analysis). Generic (0.84), Normal (0.85) and Shellcode (0.62) are the strongest. These are the same overlaps as in the Random Forest assignment, where my best forest reached macro F1 0.61 on the 30k split. More floor for Worms and DoS, or a second epoch, are the next changes I would test.

## 3.3 Prompting vs. Machine Learning Boundaries

For the Random Forest, `proto`, `service` and `state` had to go through `OneHotEncoder`: `proto` alone became over 100 binary columns, each a separate axis the trees could split on with `<= 0.5`. To the forest, `proto_tcp` and `proto_udp` were unrelated columns, an unseen value became an all-zero row, and any interaction (for example "smtp *and* a large source payload *and* source TTL 62") had to be assembled from several axis-aligned splits deep in a tree.

The LLM reads `proto=tcp`, `service=smtp` and `state=FIN` as tokens. Each token maps to an embedding learned during pre-training, so "smtp" already sits near email and mail servers, and "FIN" near connection teardown, before my fine-tuning starts. An unseen protocol name is still a sequence of known sub-word tokens rather than a blank column. Attention then lets every token weigh every other token in the flow, so the model can learn joint patterns across fields directly rather than one threshold at a time.

The flip side matters for this dataset. The LLM has no native "less than": `sbytes=14122` is several digit tokens, and the model must learn magnitude from their patterns. A tree handles `sttl <= 63.5` trivially. This is why I rounded the float fields to three significant figures (3.4). And neither method can separate flows that are identical in the available columns: my DoS / Exploits / Backdoor confusions mirror the forest's because the information is not in the features, not because of the model family.

## 3.4 Prompting Strategy

`prompter.py` builds one user message from three parts. The grader sends that message with no system turn, so I trained the same way: `build_dataset.py` calls the grader's own `csv_reader.row_fields()` and my `prompter.build_prompt()`, so training text and benchmark text are identical down to number formatting.

- **Header:** `Classify this UNSW-NB15 network flow.`, then the ten allowed types spelled exactly as the schema requires, then `Flow:`.
- **Body:** 35 of the 42 features as `key=value` lines, grouped by meaning: connection type (`proto`, `service`, `state`); size and shape (`dur`, `spkts`, `dpkts`, `sbytes`, `dbytes`, `smean`, `dmean`); TTLs (`sttl`, `dttl`, `ct_state_ttl`); throughput and timing (`rate`, `sload`, `dload`, `sinpkt`, `dinpkt`); TCP handshake (`swin`, `dwin`, `tcprtt`, `synack`, `ackdat`); application layer (`trans_depth`, `response_body_len`, `ct_flw_http_mthd`, `is_ftp_login`, `ct_ftp_cmd`); and the seven `ct_*` host/service counters. The nine float fields are rounded to three significant figures.
- **Dropped:** `stcpb` and `dtcpb` (random TCP initial sequence numbers: ten-digit noise), `sloss`/`dloss` and `sjit`/`djit` (largely redundant with packet counts and inter-packet times), and `is_sm_ips_ports` (almost always 0).
- **Footer:** `Reply with only one JSON object, no other text: {"label": "normal" or "attack", "type": "<one Type>"}`.

The assistant target in every training row is exactly `{"label": "attack", "type": "Exploits"}` (or the matching values), produced with `json.dumps`. A prompt is about 685 characters. I chose `key=value` over prose because the column names are short, every row has the same shape, and the tiny model can learn position-independent associations such as `sttl=254` without parsing sentences. Keeping the 7 noisy fields out shortens every one of the ~23,600 training prompts and every benchmark call (local inference ran at 6.57 s per row on Colab's CPU).

Evidence that the format is learned: 0 parse failures in 500 held-out rows. In Studio's **Compare in Chat** on an unseen Exploits flow, the fine-tuned model answered `{"label": "attack", "type": "Exploits"}`. The base model also produced JSON, because the footer instruction is enough for a generative model to copy the shape, but answered `"normal"` with type `"Analysis"`, which contradicts itself. The prompt carries the format; fine-tuning carries the classification.

## 3.5 Base Model Choice

I used **`LiquidAI/LFM2.5-350M`**, not `LFM2.5-Encoder-350M`. Both come from Liquid's LFM2.5 family (the decoder mixes short convolution blocks with attention), but they are built for different outputs. The 350M model is a causal decoder: at inference it predicts the next token, one at a time, until it emits an end-of-turn token, so it *writes text*. The encoder reads the whole input bidirectionally and returns vectors (embeddings or per-token representations). It does not generate a sequence; to classify with it, you would bolt on a separate classification head and the head would output a class index, not text.

The assignment requires the model itself to emit `{"label": "...", "type": "..."}` as a string, parsed with no fallback. Only a generative decoder can produce that string, so the encoder is ruled out by the output contract before accuracy even comes into it. I did not train the encoder.

The strict-JSON requirement also caught a problem that had nothing to do with training. My first F16 export answered correctly in Studio, but `model_report` returned **20/20 parse failures**, with raw outputs such as `""""…` and `label)normal)`. I tested it step by step:

- Studio's bundled `llama-server`, given the same GGUF and prompt, returned the correct `{"label": "attack", "type": "Exploits"}`.
- The official LiquidAI Q8_0 GGUF worked through `llama-cpp-python` 0.3.36.
- Re-quantising my model to Q8_0 still failed, so precision was not the cause.
- Through `llama-cpp-python`, my model answered correctly when I gave it a hand-built ChatML prompt that skipped the embedded template.

The fault was in how `create_chat_completion`, the call `model_report` makes, handled the chat template that Studio embeds in the GGUF. I replaced that template with the one from the official GGUF (`fix_gguf_template.py`). The weights are unchanged; the file shrank by 2,912 bytes. The result was 0/20 parse failures, and then the 0/500 run above. The file I submit is this repaired F16 GGUF. Without the local `model_report` run I would have submitted a model that scores zero, despite looking perfect in Studio's chat.
