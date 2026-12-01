# NEP project context

## Project overview

The Next-Edit Prediction (NEP) project studies whether a language model can predict the next code change from the code and editing history available at a given moment. It represents editing as a trajectory of code states and evaluates predictions against both immediate and later observations. The research examines edit accuracy, unnecessary changes, future alignment, persistence, and the amount of text editing still needed. It supports controlled comparisons of models and experimental conditions, including changes to training and the history shown to the model. These are offline measurements of observed code changes; they do not by themselves establish semantic correctness, developer intent, or actual time saved.

This file defines project behavior and research requirements. Development rules are provided separately in `CLAUDE.md`.

## Operating context and notebook boundaries

Experiments run in notebooks, including Google Colab and Kaggle. CPU is the default execution mode. Users can explicitly select a single GPU or multiple GPUs where the workload and model support them. Tests, post-processing, and analysis must work on CPU. Record the device actually used; an unsupported configuration must produce a clear error rather than silently changing the device, precision, or experiment.

Use notebooks to orchestrate experiments and display their procedure. Keep reusable calculations and methodological definitions in `src/`.

| Notebook | Responsibilities | Output and boundary |
| --- | --- | --- |
| Inference | Load fixed evaluation inputs and settings; prepare prompts; load the model; generate predictions; collect diagnostics; save progress; resume unfinished work. | Preserve raw observations and run metadata. This notebook does not calculate research scores. |
| Post-processing and scoring | Validate saved observations; resolve attempts under the declared policy; parse outputs; join references; compute per-example, edit-level, and temporal measurements. | Produce consolidated results and any supporting event or trajectory tables. This notebook does not run the model. |
| Analysis | Aggregate measurements; compare conditions; calculate confidence intervals and statistical tests; inspect cases; produce tables and visualizations. | Use saved results and metadata without loading model weights or rerunning generation. |

Each notebook must run cleanly and linearly, from a fresh kernel, using its declared inputs. It must not depend on hidden notebook state, cells run out of order, or another notebook having run in the same session. Platform setup should be separate from the experiment procedure. Repeating post-processing or analysis must not overwrite raw observations or require inference.

Changing a parser, metric, aggregation rule, or plot can reuse raw observations when the needed evidence was saved. Changing the checkpoint, prompt, visible context, or generation settings requires new inference. Different processing versions must remain distinguishable.

## Input contract and invariants

- Evaluation starts from cleaned, normalized trajectories with stable IDs and a known order of code states. Each example identifies its trajectory, anchor, current state, next state, and any available history or follow-up. Preserve user or other grouping IDs when available.
- The minimum trajectory has two code states: current and next. A previous state is optional. Every anchor with an observed next state can support basic current-to-next evaluation.
- This minimum supports a general next-state evaluation contract. Tasks involving patches, cursor positions, multiple files, or other context may need extra inputs and an explicit output-conversion rule; two states alone do not supply those inputs.
- The inference input contains only information available at the anchor. Targets, future states, and future-derived metadata must not enter prompts or affect generation.
- Keep the fixed list of scheduled examples independently of completed predictions. Failed, missing, skipped, and unattempted examples must remain visible after consolidation.
- Validate IDs, state types, ordering, reference alignment, and declared train/validation/test separation. Related trajectories and repeated contexts need an explicit split policy to control leakage.
- Preserve meaningful code text. Any extra normalization, filtering, history selection, or down-sampling must be documented and versioned. The last recorded state is an observed endpoint, not automatically the intended or shipped result.

Metrics must declare their input requirements. A short trajectory must not crash the evaluation because it lacks history or follow-up. Return an unavailable result with a reason when a metric cannot apply, or a censored result when observation ends before its temporal outcome is known. Continue calculating other eligible metrics. Missing observations must not be invented, bridged silently, or treated as evidence that an edit disappeared.

Data-engineering workflows will later be incorporated into the same repository as separate areas alongside evaluation. They can develop independently while producing the same normalized trajectory contract. Evaluation must not require raw-data cleaning or reconstruction to run each time.

## Inference and output collection

- Support direct model generation over the evaluation examples, with batching and optional parallel inference. Reuse a loaded model within its run. Keep different models or experimental conditions identifiable.
- Support asynchronous output collection: parallel workers may finish out of order. Every observation must retain its example, run, condition, candidate, batch, worker, and attempt identity where relevant. Never infer alignment from arrival order. Collection and saving must not wait for all workers to finish.
- Prevent duplicate completed work, lost records, and ambiguous attribution across workers or resumed sessions. Use the same result contract for serial and parallel execution.
- Support one prediction per example and, when an experiment requests it, multiple candidates. Record the candidate-selection and aggregation policy. Do not choose the best candidate using the reference unless that is an explicitly named evaluation measure.
- Record the actual model input and raw generated output, including enough token information to verify prompt boundaries, token counts, and decoding. For causal LMs, distinguish the prompt from newly generated tokens. Apply the model's expected prompt or chat format, attention masking, padding, and stopping rules.
- Keep prompt content, prompt version, chat-template identity, context limits, and output limits explicit. Record which history was retained or truncated. Experimental arms must receive comparable evidence except where context is the intended independent variable.
- Preserve raw output before parsing. The initial output contract can be a full next code state; other representations require a documented conversion to the state or edit being scored. Distinguish an empty predicted code state, no-change prediction, missing output, and invalid output.

## Diagnostics, progress, exception handling, and resume

Track the current phase, scheduled work, active work where available, completed generations, failures, skipped examples, and remaining work. Provide readable progress and logs that remain useful after a notebook session ends.

Record at least:

- Model-loading and warm-up duration, separate from scored inference.
- Generation latency and end-to-end duration, with clear timing boundaries.
- Batch size, input length, generated length, stopping behavior, and token-limit flags.
- Throughput in tokens and examples per unit time, with the numerator and time interval stated.
- GPU peak allocated and reserved memory when using GPUs; useful CPU memory observations where available. State the measurement scope and distinguish sampled readings from true peaks.
- Errors, exception type, message, processing stage, and diagnostic context sufficient to investigate failures.
- Execution segments, including a resumed session's hardware and software configuration.

Timing must account for asynchronous GPU execution. Batch latency is a batch measurement; dividing by batch size gives an amortized cost, not an independently observed latency for each example. Performance comparisons must account for hardware, precision, batch size, input/output lengths, warm-up, saving overhead, and failed attempts. More detailed profiling, such as time to first token, can be added when it serves an experiment.

Expected per-example failures should be recorded without losing completed work. Data-contract violations and programming errors must remain visible and should stop the affected operation when continuing could corrupt results. A broad exception handler must not turn every defect into an unexplained missing prediction. Do not silently substitute copying, another model, a different precision, or changed decoding settings.

Save completed observations incrementally to storage that survives loss of the notebook runtime. Resume must check that the inference inputs and effective configuration match the saved run, identify completed work, and continue only the required work. Interrupted writes must be detected and handled explicitly. The active, unsaved work may need to be repeated; completed observations must remain reusable without regeneration.

Preserve retry attempts and their reasons. A generation that returned a malformed answer is still a completed generation and must not be repeatedly sampled until it becomes valid. Define which attempt is selected without using its research score. Distinguish progress checkpoints from the model checkpoint and its revision.

## Experimental control and metadata

Save the effective experiment settings at the start of each run, including resolved defaults. Keep inference provenance separate from processing and analysis provenance.

| Area | Required context |
| --- | --- |
| Model | Checkpoint identity and immutable revision; adapter identity and checksum when used; compatible tokenizer and revision; precision and quantization. |
| Data | Source and prepared-data versions or checksums; selected examples and splits; trajectory construction, normalization, filtering, and down-sampling rules. |
| Prompts | Actual rendered input or exact input tokens; template and prompt version; visible-history policy; truncation and context budget. |
| Generation | Decoding strategy and resolved parameters; output budget; stop and special-token settings; batch and parallel execution settings; candidate count. |
| Randomness | Separate seeds or random-number policies for data splitting, training, generation, and statistical resampling where applicable. |
| Code and environment | Code revision and uncommitted-change status; dependency versions; notebook/runtime environment; relevant accelerator and numerical settings. |
| Compute | CPU or GPU selection; GPU model, count, and memory; relevant driver and runtime versions; worker allocation; execution segments. |
| Scoring and analysis | Parser and metric versions; matching, normalization, eligibility, censoring, and failure rules; metric parameters; aggregation and resampling settings. |

For stochastic inference, define how randomness relates to examples, candidates, workers, batches, and resuming. A global seed alone does not guarantee the same output after work is skipped or batches change. Record numerical settings and do not claim exact reproducibility across different hardware or software without evidence.

Compare arms on the same declared evaluation population. Change only the intended independent variables, and apply processing rules consistently across arms. A change based on inspected results must be recorded as exploratory rather than silently replacing the original protocol.

## Post-processing, analysis, and visualization

Post-processing must validate joins, identify duplicates and incomplete runs, preserve failure reasons, and keep raw text separate from parsed predictions. It must retain the counts and evidence needed to recompute metrics, not just final scalar scores. Supporting edit-level or event tables are allowed when one row per prediction cannot express the data clearly.

Metric computation must allow different application patterns and leave room for parallelization. Independent examples can be scored separately, while temporal calculations must keep the required trajectory evidence together. Pooled statistics and survival estimates require a final aggregation over the relevant results. One dataframe row operation is not a sufficient design for every metric. Avoid requiring all metrics to have the same inputs, output shape, or aggregation rule.

Analysis must support paired comparisons, meaningful breakdowns such as edit size and no-edit targets, confidence intervals, and explicitly selected statistical tests. Keep correlated anchors and candidates together when resampling. Use trajectory-level or user-level clusters according to the dependence being modeled. Recompute pooled metrics from counts inside each bootstrap sample; do not average per-example F1 when reporting micro-F1. Test-population uncertainty and variation across training seeds are different questions.

Support readable score tables, code/diff case inspection, metric distributions, performance distributions, temporal curves, and exported figures and tables. Display eligibility, coverage, sample sizes, and uncertainty alongside scores. The no-change baseline should be available on two-state inputs; a baseline requiring earlier history must declare that requirement.

## Evaluation metrics

The ten metrics below are a preliminary working set with different data and computation needs. Their formulas describe the quantities to measure, without selecting a code architecture. Parameters and matching rules must be named and versioned before results are compared.

### Shared notation and reporting rules

For example $i$, let $x_i$ be the current code state, $y_{i,h}$ the observed state $h$ recorded steps after the anchor, and $\hat y_i$ the predicted code state. The immediate target is $y_{i,1}$. Let $F_i$ be the number of observed future states. Offsets count recorded states, not elapsed time.

Let $P_i$ be edit blocks from $x_i$ to $\hat y_i$, and $R_i$ edit blocks from $x_i$ to $y_{i,1}$. Blocks identify an operation, its location in the original code, and the affected text. Let $d(a,b)$ count inserted plus deleted lines under the declared line-diff policy; a replacement counts both sides. Do not claim this is a globally minimum edit distance unless the chosen method provides that guarantee.

For one-to-one block matching, define:

$$
M(P,R)=\max_{A\text{ one-to-one}}\sum_{(p,r)\in A}q(p,r).
$$

Here $q\in[0,1]$ is a declared match credit. A preliminary joint rule is $q=L\,C\,O$: location credit $L$, content credit $C$, and operation agreement $O$. A strict location rule gives $L=1$ only at the same source-line anchor; $O=1$ only for the same operation. A soft content rule can use $C=2m/(|a|+|b|)$, where $a,b$ are normalized payloads and $m$ is their aligned matching-character count under a specified order-preserving comparison. Both empty payloads receive content credit 1; just one empty payload receives 0. The alignment, normalization, and any location tolerance must be settled explicitly. Changing them changes the metric version.

For temporal metrics, let $\rho_i(b,h)\in[0,1]$ be the fraction of edit block $b$'s intended line effects retained at offset $h$. Insertions require the introduced text at its aligned site; deletions require the removed text to remain absent at that site; replacements account for their removed and introduced text. Line shifts and duplicate text require an explicit alignment policy. Identical text elsewhere in the file is insufficient evidence. Full retention means $\rho=1$; a zero-size block is excluded.

Report scheduled, generated, valid, eligible, failed, unavailable, and censored counts. Prediction coverage is the number of valid parsed predictions divided by scheduled predictions. Unless stated otherwise, quality metrics below use valid predictions with the required reference evidence. Record their eligible population and coverage; a conditional quality score must not hide failures. For paired quality comparisons, report the common eligible population and any exclusions.

Undefined denominators produce an unavailable value and a reason. Censoring is different from an invalid generation or malformed data. No-edit cases must not receive perfect edit F1 merely because both edit sets are empty.

| Application pattern | Selected metrics | Main requirement |
| --- | --- | --- |
| Independent state comparison | 1 at the next state, 2 | A prediction and one reference state. |
| Edit extraction, matching, and pooled aggregation | 3, 4, 5 | Current code, prediction, reference, and retained counts. |
| Future lookup and trajectory windows | 1 at later horizons, 6, 7, 9 | Ordered follow-up and metric-specific window requirements. |
| First-event search over predicted blocks | 8 | Block tracking and confirmation of a durable match. |
| Event-table construction and survival estimation | 10 | Retention histories, loss events, censoring, and risk sets. |

### 1. Full-state exact match at a fixed horizon

$$
EM_h=\frac{1}{|U_h|}\sum_{i\in U_h}V_i\,\mathbf{1}[\hat y_i=y_{i,h}].
$$

$U_h$ is the scheduled population with an observed reference at offset $h$, and $V_i$ indicates a valid prediction. The summand is defined as zero for an invalid or missing prediction. Thus this scheduled-population rate counts such outputs as unsuccessful; a valid-only rate may also be shown if clearly labeled.

Use $h=1$ for next-state accuracy. At a larger $h$, this measures equality at that particular future checkpoint, not a hit anywhere before it. Equality preserves all code text, including whitespace. Missing future references are censored rather than incorrect. Two states suffice for $h=1$.

### 2. Whole-file line Jaccard

$$
J_i=\frac{|A_i\cap B_i|}{|A_i\cup B_i|},
\qquad \overline J=\frac{1}{|E|}\sum_{i\in E}J_i.
$$

$A_i$ and $B_i$ are sets of unique nonblank, trimmed lines in the prediction and immediate target; $E$ is the valid eligible population. Set $J_i=1$ if both sets are empty. The score measures shared line text but ignores line order and repeated occurrences. Unchanged code can dominate it, so it is a descriptive complement to edit accuracy. Two states suffice.

### 3. Joint edit precision, recall, and micro-F1

$$
Precision=\frac{\sum_i M(P_i,R_i)}{\sum_i|P_i|},\qquad
Recall=\frac{\sum_i M(P_i,R_i)}{\sum_i|R_i|},
$$

$$
F1=\frac{2\sum_i M(P_i,R_i)}{\sum_i|P_i|+\sum_i|R_i|}.
$$

Use the declared joint match credit and maximum total one-to-one assignment. A predicted block cannot earn credit against multiple reference blocks. Soft credit supports partial matches. Store credit and both block counts per example, then pool them across the eligible population. This differs from averaging example-level F1. A nonzero combined denominator with no credit gives F1 zero; an empty combined denominator is unavailable. Two states suffice, but block extraction and matching are more involved than a scalar row comparison.

### 4. False-intervention rate

$$
FIR=\frac{\sum_{i\in E_0}\mathbf{1}[|P_i|>0]}{|E_0|},
\qquad E_0=\{i: i\text{ valid and }|R_i|=0\}.
$$

This measures how often a model proposes a change where the observed next target has no edit under the declared diff policy. Lower is better. It is a conditional rate, so report the size of $E_0$ and the prevalence of no-edit targets. A later matching change does not erase an immediate false intervention. An empty $E_0$ is unavailable. Two states suffice.

### 5. Pooled remaining-work reduction

$$
W_i=d(x_i,y_{i,1}),\qquad D_i=d(\hat y_i,y_{i,1}),
$$

$$
WorkReduction=1-\frac{\sum_{i\in E_+}D_i}{\sum_{i\in E_+}W_i},
\qquad E_+=\{i:i\text{ valid and }W_i>0\}.
$$

This compares the line work remaining after a prediction with the line work needed from the current state. A value of 1 removes all measured work; 0 gives no net reduction; negative values introduce extra work. Larger reference changes carry more weight. This ratio of totals differs from the mean of per-example percentage reductions. No-edit targets are excluded from this ratio and remain visible through intervention diagnostics. It is a text-edit proxy, not measured human effort. Two states suffice.

### 6. Stable next-edit micro-F1

$$
R_i^{(k)}=\{r\in R_i:\rho_i(r,h)=1\text{ for every }h=1,\ldots,k\},
$$

$$
StableF1_k=\frac{2\sum_{i\in E_k}M(P_i,R_i^{(k)})}
{\sum_{i\in E_k}|P_i|+\sum_{i\in E_k}|R_i^{(k)}|}.
$$

$E_k$ contains valid examples with at least $k$ future states. The parameter $k$ includes the immediate target: $k=2$ requires the target and one following state. Match predictions against only those immediate reference blocks retained through the full window. Retain all predicted blocks in the precision denominator, including unmatched or transient proposals. Insufficient follow-up is censored; it is not evidence of instability. Use the same empty-denominator rule as edit F1. This needs temporal filtering before matching and pooled aggregation.

### 7. Durable future edit F1: Future@W

For each candidate offset $j$, form reference edits from the original anchor to $y_{i,j}$. Keep the blocks retained for $k$ consecutive states starting at $j$; call this set $R_{i,j}^{(k)}$.

$$
f_i(j)=\frac{2M(P_i,R_{i,j}^{(k)})}{|P_i|+|R_{i,j}^{(k)}|},
\qquad Future_i@W=\max_{1\leq j\leq W}f_i(j).
$$

Report the mean of these per-example best scores, clearly labeled as a macro-average. Exclude undefined candidate scores from the maximum; if every candidate is undefined, report unavailable. The complete-window population needs $W+k-1$ future states. Shorter traces are censored for this complete-window score.

This measures whether the prediction aligns with a durable change at some future checkpoint. It is an optimistic window-based alignment score, not next-step accuracy or pooled micro-F1. Larger windows offer more chances to match. Use the same $W$, $k$, and alignment rules across arms. This requires repeated reference construction, temporal filtering, matching, and a within-example maximum.

### 8. Durable anticipation lead time

$$
Lead_i(p)=\min\{j:1\leq j\leq W,\ \rho_i(p,j+\ell)=1
\text{ for all }\ell=0,\ldots,k-1\}.
$$

For each predicted block $p$, find the start of its first confirmed run of full retention. Report its distribution and the mean or median among blocks with a confirmed run. A lead of 1 starts at the next observation; 3 starts three recorded states after the anchor. This measures the start offset, not the end of the confirmation window.

Always report the fraction of predicted blocks that obtain a confirmed run. A conditional mean alone can make a model with very few matches look favorable. No run in a fully observed window is an observed non-hit; inadequate follow-up leaves an unresolved, censored search. Neither becomes a lead of zero. Snapshot lead is not wall-clock lead, and a larger offset is not automatically better.

### 9. Weighted predicted-edit durability

$$
r_{i,h}=\frac{1}{|P_i|}\sum_{p\in P_i}\rho_i(p,h),\qquad
Durability_i(H,\alpha)=
\frac{\sum_{h=1}^{m_i}\alpha^{h-1}r_{i,h}}
{\sum_{h=1}^{m_i}\alpha^{h-1}},
\qquad m_i=\min(H,F_i).
$$

Use $0<\alpha\leq1$. This averages retained fractions across predicted blocks, then across observed future states. Smaller $\alpha$ gives earlier observations more weight; $\alpha=1$ weights them equally. A prediction with no edit has no durability value. Unrelated later edits do not count as loss if the predicted effects remain at their aligned sites.

An available-follow-up value must report $m_i$ and its censoring status. Primary fixed-$H$ comparisons should use complete $H$-state follow-up, so unequal trace lengths do not silently change the measurement window. This metric allows partial retention and later recovery; it differs from first-loss survival.

### 10. Predicted-edit survival over editing progress

Track predicted blocks fully matched and retained at the immediate target. Define later editing progress as:

$$
u_{i,j}=\sum_{\ell=2}^{j}d(y_{i,\ell-1},y_{i,\ell}),\qquad u_{i,1}=0.
$$

A block fails at its first later observation with $\rho<1$. If observation ends while it remains intact, its duration is right-censored. Using event progress values $b$, estimate:

$$
\widehat S(B)=\prod_{b\leq B}\left(1-\frac{f_b}{n_b}\right),
$$

where $f_b$ is the number of first failures at $b$ and $n_b$ is the number still at risk immediately before it. This Kaplan-Meier curve estimates continued intact retention through a changed-line budget $B$, conditional on the initial match. Report the initial match population, censoring, and numbers at risk. A later restoration does not erase the first failure.

Loss is observed at recorded checkpoints, not at an exact unobserved edit moment. State assumptions about censoring and how ties or zero-progress transitions are handled. A two-state trace provides no later retention evidence; it can contribute only a zero-duration censored observation, not evidence of long survival. This metric needs an edit-level event table and population-level estimation; uncertainty must account for blocks sharing trajectories or users.

### Metric safeguards

Keep mathematical definitions separate from convenient dataframe operations. Complex metrics may need shared diff evidence, block alignment, trajectory scans, event tables, or global aggregation. Reusing intermediate evidence must not change the meaning of a metric.

Before enabling a temporal metric, verify its treatment of insertions, deletions, replacements, repeated lines, line shifts, partial loss, restoration, and unrelated edits. If its required matching or retention rule is not defined, report it as unsupported rather than inventing a score. Choose the primary endpoint before comparing model results; the working set does not imply that every metric is equally important or available for every trajectory.

## CI and integration-test requirements

Maintain a small end-to-end integration suite that runs both locally on CPU and in GitHub Actions. It must not require a GPU, large model downloads, paid services, or a full research dataset.

Use simple, simulated code trajectories and a deterministic model substitute: a simple function that returns the same predefined output on every generation call. Store independently pre-calculated expected scores so tests check the metric definitions rather than reproduce their implementation.

The fixture must cover two-state inputs and longer trajectories, correct predictions, no-change cases, wrong or partial edits, persistence, loss and restoration, and insufficient follow-up. Include checks for missing or invalid outputs, identity and join errors, interrupted/resumed work, and out-of-order result collection where parallel execution is supported.

Each added metric must expand the fixture and expected-score checks to cover that metric, including eligibility, undefined denominators, and censoring where relevant. Verify the required intermediate counts and pooled results, not just a final display value. Keep the full integration suite small, deterministic, and quick enough for routine local use and GitHub Actions.
