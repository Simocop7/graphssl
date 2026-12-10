# Analyses fixed in advance

The rules of the analyses of the study that were fixed before the results they apply to,
copied verbatim, by script, from the planning file as it stood at the commit that fixed each one.
Those commits belong to a development history that also holds private notes and is not part of
this repository. This is the authors' own record, not an external registration. What had been seen
by then is listed in the appendix of the paper ("Analyses fixed in advance").

## Label-free prediction test

Commit `0bd9039`, 2026-10-26 04:05 UTC.

> **Part 2: label-free prediction of the gain. Fixed on 2026-10-26, before any result on the
> test datasets was looked at; do not change it after.**
> - **Target:** the gain over the untrained encoder, GraphSSL probe, standard split (Planetoid
>   public, ogbn-arxiv official, random split 0 elsewhere), per (dataset, backbone, method),
>   averaged over seeds.
> - **Candidates, a closed list. Each is tested alone, with no combinations.** Every metric is
>   averaged over seeds, and higher is predicted to mean a larger gain.
>   1. effective rank (RankMe, Garrido et al. 2023)
>   2. distance from the untrained encoder, 1 − linear CKA, same seed
>   3. smoothing gained, (edge_cos − pair_cos) of the model minus that of the untrained encoder,
>      same seed
>   4. uniformity, negated (−uniformity; Wang & Isola 2020)
> - **Statistic:**
>   - Spearman ρ between metric and gain across the 7 methods, within each (dataset, backbone)
>   - primary: the mean ρ over the test groups, with a 95% seed-bootstrap interval (seeds
>     resampled within each cell, everything recomputed)
>   - secondary: the number of groups with ρ > 0, and the selection regret (the gain of the
>     best method minus that of the method the metric ranks first, in points) against the
>     expected regret of a uniformly random choice
> - **Development set:** Cora, CiteSeer (all backbones). Decisions about the code and the
>   presentation may use it.
> - **Test set, homophilous:** PubMed, Amazon Computers, Amazon Photo, Coauthor CS, ogbn-arxiv.
>   arxiv-year is reported separately, because smoothing is predicted *not* to help there.
> - **"Predicts"** means the interval of the test mean ρ excludes 0 *and* the mean regret is
>   below random. Any other outcome is reported as it is, with no further metrics tried.
> - **Sensitivity, not part of the decision:** the same with the gain measured by kNN.
>
> **Out of scope** (go in Limitations):
> - heterogeneous graphs (ogbn-mag)
> - graph-level tasks in the main text (ZINC stays in the appendix)
> - training budget beyond the existing ablation
> - tuning beyond optimizer × learning rate
> - methods or backbones beyond those listed

## Definitions of the trajectories (E4)

Commit `2c83ccc`, 2026-10-27 05:03 UTC.

> ## E4 in detail (added 2026-10-27)
>
> **Why.** The supervisor asked (27 Oct) where models collapse, what changes in the embeddings,
> whether a model collapses at once or starts well and then loses it, and whether the optimizer
> changes the trajectory. It also answers an objection to the whole study: every E1/E3 number is
> an endpoint after 300 steps, and a reviewer can ask whether the ranking is a property of that
> stopping point. E4 measures the stopping point as a factor *within* the existing budget (it
> does not extend it: that stays out of scope).
>
> **How.** `run_benchmark.py --trajectory`: the final evaluation (GraphSSL probe with L2 picked on
> validation, kNN, effective rank), the label-free geometry of M (pair_cos, edge_cos, uniformity,
> feature scale) and the linear CKA to the step-0 embeddings, at each listed step; the loss of
> every step. The evaluations run on a forked RNG: the step-300 results are bit-identical to the
> same run without `--trajectory` (checked on Cora, DGI + GIN; without the fork they were not,
> because `LogRegEvaluator` builds an `nn.Linear`, whose default init draws random numbers, and
> zeroes it). Queues `E4-gcn`, `E4-gin`, `E4-transformer` of `paper_manifest.py`, worktree
> `graphssl-runs-e4`, 2 threads each. E4's AdamW 5e-4 cell is its own run (Mac CPU, 2 threads,
> 5 seeds): compare it with E4's other cells, not with E1 or E3.
>
> **What had been seen before these definitions were fixed:** E3's endpoints, and one pilot
> trajectory (DGI + GIN, Cora, seed 0: loss ≈ 0 by step 75, test accuracy peaks at step 100,
> 69.7, ends at 66.1; pair_cos falls 0.85 → 0.54 by step 30, then back to 0.84).
>
> **Questions and definitions, fixed before the E4 runs.** Per (cell, dataset, backbone, method),
> curves averaged over seeds, intervals by seed bootstrap. Descriptive: the thresholds are fixed
> now so that the summary is not tuned to the data, and every curve is shown.
> 1. *Is the ranking at step 300 the ranking elsewhere?* Kendall τ between the method ranking
>    at step t and at step 300, per (cell, dataset, backbone), against t. And the ranking with
>    each method stopped at its own best-**validation** step against the one at 300 (would early
>    stopping on validation change the conclusions of E1?).
> 2. *Shape of a trajectory* (test accuracy, GraphSSL probe):
>    - *late decline*: test accuracy at the best-validation step exceeds the one at 300 by
>      at least 1 point, with a seed-bootstrap 95% interval that excludes 0;
>    - *never learns*: the best test accuracy over all steps is less than 1 point above step 0;
>    - otherwise *rises and holds*.
> 3. *Collapse, and when* (first step at which it holds, seed-averaged):
>    - *divergence*: non-finite embeddings in any seed;
>    - *dimensional*: effective rank below 10;
>    - *directional*: pair_cos above 0.95.
>    Reported with the step-0 value, since an untrained GIN is already at pair_cos 0.85.
> 4. *Optimizer:* per method, the shape class, the peak step and the decline in each cell; and
>    the E3 claim re-read at each method's best-validation step instead of at step 300.

## Training budget (E5)

Commit `63396cc`, 2026-10-28 06:33 UTC.

> **E5: training budget** (fixed now, before any run).
> - *Question.* Does a ten times longer budget change the gain over the untrained encoder where
>   the paper says it is small (GCN on the Amazon and Coauthor graphs), and does the grouping of
>   representations by backbone survive it?
> - *Design.* One device per dataset for the whole of E5. Complete runs at **300 and 3,000
>   steps** (separate runs: BGRL, AFGRL and GraphDINO anneal their teacher momentum over the run
>   length, so step 300 of a long run is a different model), shared protocol otherwise (AdamW
>   5e-4, constant learning rate), seeds 0–4, the eight objectives. The 3,000-step runs are also
>   evaluated at steps 300, 600, 1,000, 2,000 and 3,000 (`--trajectory`, forked RNG). Models
>   saved at the end of both budgets.
>   - primary: GCN on Amazon Computers, Amazon Photo, Coauthor CS; Cora as the citation-graph
>     comparison
>   - grouping: GIN and Transformer on Cora as well, for the cross-backbone CKA control
>   - cost rule (fixed now, independent of results): an objective whose measured cost exceeds 45
>     minutes per 3,000-step seed on its device runs with seeds 0–2 instead of 0–4
> - *Quantities.* Per (dataset, objective), regularized probe, standard split, gains over the
>   untrained encoder of the same seed: G300 (300-step run), G3000 (3,000-step run, end),
>   Gstop (3,000-step run at its best mean-validation evaluation step). Δ = Gstop − G300, mean
>   over objectives, 95% seed-bootstrap interval (seeds resampled, paired).
> - *Decision rule for claim C3* ("with a GCN the average objective adds 0.2 to 1.4 points on
>   the Amazon and Coauthor graphs"). If on any of the three datasets Δ ≥ 1.0 point with an
>   interval that excludes 0, the paper reports the small gains as budget-dependent and states
>   them per budget. Otherwise C3 stands, and E5 is cited as the test it passed. Per-objective Δ
>   is reported either way; the rule uses the mean over objectives only.
> - *Grouping (descriptive, rule fixed now).* On Cora at 3,000 steps, the backbone grouping
>   "holds" if the mean CKA of same-backbone, other-objective pairs across seeds exceeds that of
>   same-objective, other-backbone pairs by at least 0.10 (at 300 steps: 0.47 vs 0.29). Also
>   reported: CKA to the untrained encoder at 300 vs 3,000 steps.
> - *Cost, measured 28 Oct on the Mac GPU* (60 steps of each, GCN, probes included): Amazon
>   Photo AFGRL 41 s, GraphCL 42 s, GraphMAE 50 s per 60 steps, so every objective is under 45
>   min per 3,000-step seed there: no three-seed exception on E5-mps. Coauthor CS on the Mac GPU
>   would need about 110 min per GraphCL seed: E5-V's costs are measured on the A2 before its
>   launch, and the exceptions written into `E5_THREE_SEEDS` then. Total E5: about 1.5–2 days of
>   GPU over the two machines (the 6–10 h said on 28 Oct was too low).
> - *Seen before fixing this rule:* E1 and E4 (300 steps); the teacher-student ablation of
>   CLAUDE.md (BGRL and Barlow Twins with GCN on Cora/CiteSeer at 3,000 steps, both lower than at
>   300). No run on the Amazon or Coauthor graphs beyond 300 steps.

## Optimizer and learning rate on the Amazon and Coauthor graphs (E3)

Commit `9263d36`, 2026-10-29 09:03 UTC.

> ## E3 on the Amazon and Coauthor graphs (added 2026-10-29, fixed before any of its runs)
>
> - *Why.* C3's small GCN gains (the average objective adds 0.2–1.4 points on Amazon Computers,
>   Amazon Photo, Coauthor CS) are the claim most exposed to "the protocol is untuned" (O1), and
>   E3 tuned only Cora / CiteSeer, where with a GCN tuning lifts the average objective by +0.9
>   [0.2, 1.1] (Cora) and +3.5 [2.9, 4.0] (CiteSeer). E5 tests the budget, not the learning rate.
>   Decided with the user on 29 Oct.
> - *Design.* E3's ten cells unchanged, its AdamW 5e-4 cell rerun as this extension's own shared
>   cell, 300 steps, seeds 0–4, the eight objectives, **GCN only**, on the three datasets. Each
>   dataset on the device of its E1 runs: Amazon Photo then Amazon Computers on the Mac CPU (3
>   threads), Coauthor CS on the Mac GPU (2 threads, after E5-mps). Worktree
>   `graphssl-runs-e3x`, queues `E3X-amazon` and `E3X-cs` (`paper_manifest.py`), results in
>   `e3/<cell>/<dataset>/` beside E3's. Selection as in E3 (`analyze_e3.py`): each objective at
>   the cell with its best mean validation accuracy, a cell with a diverged seed never chosen.
> - *Decision rule for C3.* Mean lift = tuned − shared, averaged over the objectives, 95% seed
>   bootstrap with the selection inside every replicate. If on any of the three datasets the mean
>   lift is ≥ 1.0 point with its interval above 0, C3 is reported as protocol-dependent: the
>   paper gives the gains at the shared cell and at each objective's tuned cell side by side, and
>   the abstract says the small GCN gains hold at the shared protocol. Otherwise C3 stands and
>   this extension is cited as the test it passed. Per-objective lifts and Kendall τ are reported
>   either way. `analyze_e3.py` prints the verdict.
> - *Grid edge (conditional, fixed now).* If a dataset's verdict is "stands" and an objective's
>   chosen cell is the lowest or highest learning rate of its optimizer, that objective gets one
>   more cell beyond that edge on that dataset, in the grid's 1–5 pattern (AdamW 5e-5 or 5e-2, SGD
>   5e-4 or 5e-1), same device and seeds, and the rule is re-evaluated with it. Not needed for a
>   "protocol-dependent" verdict, which a wider grid would only strengthen.
> - *Not added, on purpose.* GIN and the Transformer: their gains on these datasets are already
>   1–14 points and tuning only adds to them, so it cannot weaken a claim, and E3 already measures
>   their ranking under tuning. PubMed: gains of 5.6 points are not at risk. Tuning beyond
>   optimizer × learning rate (augmentations, width, depth) and the joint learning rate × budget:
>   Limitations, with the BGRL paper's tuned gains on these datasets (+1.1 to +3.9) as the outside
>   reference. **ogbn-products is cut** (never started): ogbn-arxiv answers O4, and no claim waits
>   for it.
> - *Cost*, from E1's per-seed times on the same devices (300 steps, the eight objectives, E1 ran
>   beside other queues): Amazon Photo ~960 s per seed → ~13 h; Amazon Computers ~2,300 s → ~32 h;
>   Coauthor CS ~3,000 s on the Mac GPU → ~42 h.
> - *Free check, not a factor.* The Amazon shared cell runs on E1's device and thread count, so
>   its seeds 0–4 should repeat E1's: reported as a replication point.

## Parameter-free reference on WikiCS (E6)

Commit `6cf6db9`, 2026-11-13 17:16 UTC.

> ## E6: a parameter-free reference (added 2026-11-14, fixed before any WikiCS run)
>
> - *Why.* A post hoc check on 13 Nov (the user asked for a review while waiting for the
>   supervisor; analysis of saved models only) found two things the paper does not show.
>   (1) The raw-features baseline depends on the probe: our probe standardizes the features,
>   which hurts the sparse bag-of-words of the Planetoid graphs (raw features, Cora / CiteSeer /
>   PubMed, ours vs liblinear: 52.6 / 47.5 / 67.0 vs 60.2 / 62.4 / 72.9, both already in the
>   probe files), so "what the architecture adds" is probe-dependent. (2) Logistic regression on
>   the features propagated twice over the GCN-normalized adjacency (A^2X, SGC's features, no
>   parameters) matches the trained GCN objectives: with each representation scored by the
>   regularized probe that is better on validation (ours or liblinear), it is above all eight
>   GCN objectives on Amazon Computers, Amazon Photo and CiteSeer, seven of eight on Cora and
>   Coauthor CS, five of eight on PubMed; 15 of the 144 SSL models (any backbone) are above it.
>   Both are post hoc and are reported as such. FastGCL (Wang et al., arXiv 2205.00905) reported
>   untrained SGC level with BGRL on the Amazon and Coauthor graphs. Decided with the user on
>   14 Nov ("launch everything if useful and relevant").
> - *Claim C10 (post hoc, six datasets).* With a GCN under the shared protocol, the average
>   objective does not exceed logistic regression on A^2X: mean over the eight objectives of
>   (objective − A^2X), probe chosen on validation per representation, standard split: Cora
>   −2.9, CiteSeer −6.6, PubMed −0.9, Amazon Computers −1.2, Amazon Photo −0.6, Coauthor CS −0.9.
> - *Out-of-sample test.* WikiCS (Mernyei & Cangea 2020; 11,701 nodes, dense 300-d features, 10
>   classes, edge homophily 0.65), never used in this study. Its public split 0 (580 / 1,769 /
>   5,847) is the standard split; the 10 random 10/10/80 splits of E2 for the split check. E1
>   there: eight objectives, the untrained encoder and the two supervised references, GCN, GIN and
>   the Transformer, 10 seeds, shared protocol, models saved; all on the VM's A2 (one device),
>   from a clean worktree at the commit that adds this section. Scored on the Mac CPU with the E2
>   protocols, plus the input-feature rows (raw, A^1X, A^2X, PCA-256 of A^2X).
> - *Probe of the rule.* For each representation (every model seed, the untrained encoder, the
>   input-feature rows), the regularized probe, ours or liblinear, with the higher validation
>   accuracy on the standard split (ties: ours). K = 2 (the depth of the encoders) is fixed: A^1X
>   and the PCA are reported, never chosen.
> - *Decision rule for C10.* D = mean over the eight GCN objectives of (seed-mean test accuracy −
>   A^2X test accuracy), 95% seed bootstrap (seeds resampled within each objective; A^2X has no
>   seed). If D ≥ 1.0 point with an interval that excludes 0, the paper states C10 for the six
>   datasets only and reports WikiCS as the counterexample, with D. Otherwise C10 stands and
>   WikiCS is cited as the out-of-sample test it passed. Reported either way: D per objective,
>   the number of GCN objectives above A^2X, the models of any backbone above it, D under ours
>   and under liblinear separately, and on the random splits (our probe).
> - *Not part of the rule, reported:* raw features vs the untrained encoders under each probe on
>   dense features (whether the probe-dependence of (1) is specific to bag-of-words).
> - *WikiCS enters nothing else*: not the variance shares, the rankings, the label-free test or
>   any other claim's numbers. The six-dataset analyses stay byte-identical (results in
>   `benchmarks/paper/e6/`, models in `models_e6*`).
> - *Seen before fixing this rule:* everything of the six datasets and ogbn-arxiv; on WikiCS,
>   FastGCL's Table 1 (another protocol: untrained GCN 77.97, untrained SGC 77.44, DGI 77.31,
>   GRACE 78.50, BGRL 79.98, AFGRL 77.62; i.e. objectives above the untrained encoders by up to
>   2.5 points, the largest of their five datasets) and a 3-step smoke run of GraphCL and DGI
>   with a GCN (seed 0, Mac CPU: 78.1 and 78.0, our probe). No input-feature row and no trained
>   model on WikiCS was scored.
> - *Also in E6, no rule (descriptive):* the input-feature rows of the six datasets, ogbn-arxiv
>   and arxiv-year under the E2 protocols (`paper_e6.sh baselines`); the split-half noise
>   ceiling of Kendall's τ (whether the disagreement between backbones exceeds what two halves
>   of the seeds of one backbone show).
> - *Cost.* Preflight on the A2 first (every command, 3 steps). Expected a few hours of GPU for
>   training, about an hour of Mac CPU for the scores.

*Note to the E6 rule, not part of it (recorded in the planning file on 14 Nov, 01:37 HKT, at
commit `16e660f`, before any WikiCS model was scored).* The six-dataset numbers in *Why* and
*Claim C10* above came from a scratch script that keyed probe rows by name, so the untrained BGRL
rows replaced the trained BGRL. Keyed by checkpoint (`analyze_propagation.py`), D is Cora −1.9,
CiteSeer −5.5, PubMed −0.2, Amazon Computers −1.0, Amazon Photo −0.6 and Coauthor CS −0.7, and 16
of the 144 models of any backbone are above A^2X (not 15). The counts of GCN objectives above
A^2X are unchanged, and the rule on WikiCS does not use these numbers.

## Normalization statistics at evaluation (E7)

Commit `f0fb47d`, 2026-11-19 14:46 UTC.

> ## E7: normalization statistics at evaluation (added 2026-11-19, fixed before its runs)
>
> - *Why.* A review of the draft on 19 Nov (the user asked for a deep analysis, then for every
>   point to be fixed "whatever it costs") found that the untrained encoder is evaluated with the
>   initial running statistics of its BatchNorm layers (mean 0, variance 1: in eval mode the layers
>   leave their input unchanged), while every trained model holds statistics accumulated over its
>   training passes. The reference therefore differs from a trained model in two ways, its
>   weights and its normalization statistics, and part of a measured gain can come from the
>   second. The embedding scale the paper uses to explain the 100-step probe's inflation (5–290×
>   smaller untrained embeddings) is this difference.
> - *Definition.* "Graph statistics": the running statistics of every BatchNorm layer are reset
>   and recomputed as the cumulative average over one forward pass of the model's own `forward()`
>   on the clean full graph, with only the BatchNorm layers in train mode (dropout and every other
>   layer in eval mode), no gradient, no label; then the usual eval-mode extraction. Implemented as
>   `extract_embeddings(..., norm_stats="graph")` (on a copy of the model) and
>   `compare_probes.py --norm-stats graph`. "Running statistics": the evaluation used so far
>   (`--norm-stats running`, the default).
> - *Scope.* Every saved E1 model of the six datasets except the supervised references: the eight
>   objectives and the untrained encoder, three backbones, 10 seeds (270 checkpoints per dataset).
>   The supervised references are not ranked and enter no claim tested here (the GCN of the
>   standard recipe has no normalization layer). E2's probes on the standard split: adam100 (20
>   initializations), adam5000, liblinear, ours, and kNN; no random splits, no `_std` / `weakl2`
>   controls. **Both conditions are scored by the same script on the same device and thread count
>   (Mac CPU, OMP_NUM_THREADS=3, the setting of E2)**, so every comparison is paired, and the
>   running rows double as a check that E2 reproduces (preflight, 19 Nov: two Cora checkpoints
>   identical to E2 to the digit under adam100, liblinear, ours and kNN). ogbn-arxiv and arxiv-year
>   (standard split): the 81 checkpoints with adam100, ours and kNN, both conditions on one device
>   (the A2 if reachable, otherwise the Mac GPU); they are descriptive and enter no verdict below.
>   WikiCS is not included (E6: WikiCS enters nothing else). Results in `benchmarks/paper/e7/`.
> - *What stays as it is.* Every analysis fixed before (label-free test, E4, E5, E3 on Amazon and
>   Coauthor, E6) and every main table use running statistics, as when they were fixed. E7 is
>   reported next to them, and the text says where a claim depends on the statistics.
> - *Rule R1 (C3, small GCN gains).* On Amazon Computers, Amazon Photo and Coauthor CS, the mean
>   gain of the eight GCN objectives over the untrained GCN, our probe, standard split, with the
>   objectives and the untrained encoder both under graph statistics, minus the same mean gain under
>   running statistics; 95% bootstrap over the 10 seeds (a seed's models resampled together, gains
>   paired by seed). If on any of the three it is ≥ 1.0 point with its interval above 0, C3 is
>   reported as dependent on the normalization statistics, with both gains side by side. Otherwise
>   C3 stands under both.
> - *Rule R2 (C10).* E6's D (valsel probe: ours or liblinear, whichever is better on validation, per
>   representation; mean over the eight GCN objectives of the seed-mean test accuracy minus that of
>   Â²X; 95% seed bootstrap) with the objectives under graph statistics, on each of the six
>   datasets. If D ≥ 1.0 with its interval above 0 on any of them, C10 is stated "with the models'
>   own statistics" and that dataset is reported. Otherwise C10 stands under both.
> - *Rule R3 (C4 and C5, the probe's two biases).* Inflation of a cell = mean gain of the eight
>   objectives under adam100 minus their mean gain under our probe (standard split, both the
>   objectives and the untrained encoder under the same statistics). I_run and I_graph = the mean
>   inflation over the 9 cells with many labels (Amazon Computers, Amazon Photo, Coauthor CS × three
>   backbones) under each condition. If I_graph < I_run / 2, the paper attributes the inflation
>   mainly to the untrained encoder's initial normalization statistics, not to the probe alone,
>   in the abstract and in the probe section. Otherwise the inflation is reported as a property of
>   the probe under both. Deflation: if under graph statistics adam100 still deflates the mean gain
>   (inflation < 0) in at least 6 of the 9 cells with 20 labels per class (as under running
>   statistics), the overfitting bias stands; otherwise it is reported as dependent on the
>   statistics.
> - *Descriptive, no rule:* the share of the variance of the gain explained by the backbone (our
>   probe, standard split, both conditions); the spread of the untrained backbones; the untrained
>   GIN's effective rank on the Amazon graphs; the gains under kNN; ogbn-arxiv and arxiv-year.
> - *Seen before fixing this rule:* everything of E1–E6 under running statistics; a scratch
>   diagnostic on 19 Nov of the **untrained encoders only** (Mac CPU, 4 threads; seeds 0–2 on Cora
>   and CiteSeer, 0–1 on Amazon Computers and Coauthor CS; adam100 with 5 initializations),
>   running → graph statistics, ours / kNN / adam100: Cora GCN 72.4 → 71.9 / 59.6 → 65.6 / 71.0 →
>   69.9, GIN 40.7 → 50.2 / 27.3 → 47.2 / 40.1 → 50.9, Transformer 49.4 → 55.4 / 29.7 → 46.1 /
>   46.3 → 49.1; CiteSeer GCN 58.4 → 58.9 / 50.2 → 50.8 / 58.0 → 54.0, GIN 36.6 → 40.3 / 27.2 →
>   32.6 / 36.6 → 39.6, Transformer 45.2 → 45.2 / 33.2 → 38.5 / 40.9 → 40.0; Amazon Computers GCN
>   87.3 → 87.4 / 87.0 → 85.0 / 80.7 → 87.3, GIN 79.7 → 77.7 / 76.9 → 78.6 / 67.4 → 76.5 (rank 4.8
>   → 62.5), Transformer 76.3 → 79.4 / 50.8 → 61.8 / 74.8 → 76.7; Coauthor CS GCN 91.1 → 90.8 / 89.5
>   → 89.8 / 82.5 → 90.4, GIN 80.7 → 80.0 / 69.1 → 78.7 / 57.9 → 77.5, Transformer 86.5 → 86.5 /
>   65.4 → 83.4 / 83.6 → 84.4; and the preflight's graph-statistics row of the untrained GCN, Cora
>   seed 0. No trained model under graph statistics, and nothing on PubMed, Amazon Photo or
>   ogbn-arxiv under graph statistics.
> - *Cost.* From E2's probe times: about 7.7 h of single-stream Mac CPU for both conditions on the
>   six datasets, in two streams; ogbn-arxiv a few hours on the A2 (about twice that on the Mac
>   GPU). Preflight first (every dataset, both conditions, two checkpoints).

## Row-normalized features (E8)

Commit `f0fb47d`, 2026-11-19 14:46 UTC.

> ## E8: row-normalized features (added 2026-11-19, fixed before its runs)
>
> - *Why.* The study feeds every encoder the node features as PyG distributes them. DGI, GRACE and
>   the PyGCL examples divide each Planetoid node's features by their sum (PyG's
>   `NormalizeFeatures`). C10 compares the GCN objectives with Â²X computed from the same raw
>   features; a reviewer can ask whether it holds with the usual preprocessing.
> - *Design.* Cora, CiteSeer and PubMed (the bag-of-words graphs where row normalization is the
>   convention), GCN only (C10 concerns the GCN), the eight objectives and the untrained encoder,
>   seeds 0–4, the shared protocol otherwise, row-normalized features (`run_benchmark.py
>   --features rownorm`), models saved in `models_e8*/`, results in `benchmarks/paper/e8/`. Mac
>   CPU, 3 threads (E1's device for these datasets), one stream. Scored with `compare_probes.py
>   --features rownorm` with ours and liblinear on the standard split, kNN, and the input rows of
>   the row-normalized features (raw, Â¹X, Â²X, PCA-256 of Â²X).
> - *Rule (C10).* D_rn = mean over the eight GCN objectives of (seed-mean test accuracy over seeds
>   0–4 − test accuracy of Â²X of the row-normalized features), valsel probe as in E6, 95% seed
>   bootstrap. If D_rn ≥ 1.0 with its interval above 0 on any of the three datasets, C10 is stated
>   for raw features only and that dataset is reported. Otherwise C10 holds with either
>   preprocessing. Reported either way: D_rn per objective; the objectives against the better of
>   the two Â²X (raw or row-normalized); E1's D on seeds 0–4; the untrained GCN.
> - *Seen before fixing this rule:* nothing with row-normalized features under the shared protocol.
>   Known from elsewhere: the GraphMAE validation of 28 Oct (CLAUDE.md; its reference recipe, not
>   the shared protocol, row-normalized features, Cora 81.9 / 80.7 at 1,500 epochs) and SGC's
>   published accuracies on Â²X of row-normalized features (Wu et al. 2019: 81.0 / 71.9 / 78.9).
> - *Cost.* From E1's per-seed times on the Mac CPU: about 3.1 h of training (PubMed's GraphCL and
>   AFGRL most of it), a few minutes of scoring. Preflight first (every objective, 3 steps, each
>   dataset).

## Label budgets, heterophilous graphs and joint tuning (E9, E10, E11)

Commit `8afa4a5`, 2026-11-26 06:03 UTC. The configurations of E11's search were drawn and
committed in the same commit (`benchmarks/paper/e11/configs.json`).

> ## E9, E10, E11: the three edges of C10 (added 2026-11-26, fixed before their runs)
>
> *Why.* After the 21 Nov revision the paper rests on C10 (with a GCN, the average objective does
> not exceed logistic regression on Â²X). The user asked (26 Nov, before a call with the
> supervisor) for the runs that make the paper strong while keeping its focus: each of the three
> tests below attacks C10 from the side a reviewer would take, and each can change what the paper
> says. Nothing else is run.
>
> | | Objection to C10 | Test | Changes the paper if |
> |---|---|---|---|
> | E9 | "SSL is for few labels; 20 per class or 10% is plenty" | the saved models refitted with 1–20 labels per class | pretraining leads Â²X at some budget on most graphs |
> | E10 | "Â²X only works where labels follow edges" (already the scope sentence) | three heterophilous graphs, every objective and backbone | an objective adds beyond the best parameter-free filter |
> | E11 | "the shared protocol is untuned" (E3/E5 tuned lr, optimizer and budget only) | a joint random search per objective, GCN, six datasets | tuned objectives exceed Â²X |
>
> Common to the three: valsel = for each representation (and each fit), the regularized probe with
> the best validation score (ties: the first listed); bootstrap = 2,000 replicates, seed 0,
> percentile interval, seeds (E9: seed–draw indices) resampled jointly for every objective and the
> reference; a cell *favors pretraining* when its D ≥ 1.0 point and the interval's lower bound > 0.
>
> ### E9: label budgets
>
> - *Design.* The seven graphs with node-level E1 models: Cora, CiteSeer, PubMed, Amazon Computers,
>   Amazon Photo, Coauthor CS (`models/`, `models_untrained/`) and WikiCS (`models_e6*`). Rows: every
>   saved SSL model (8 objectives × 3 backbones × 10 seeds), the untrained encoders (running
>   statistics, and again with graph statistics), raw X, Â²X and PCA-256 of Â²X. Supervised models
>   are excluded (their encoders saw the standard training labels). No training.
> - *Budgets.* K ∈ {1, 2, 5, 10, 20} labelled nodes per class, from the pool of nodes outside the
>   standard validation and test sets; 10 draws, nested across K (draw i permutes each class with
>   seed 10,000 + i and takes the first K; a class with fewer than K pool nodes gives all it has).
>   A model of seed s is scored on draw s; the input rows on every draw. Test: the standard test set.
> - *Probe.* valsel over {ours, ours standardized with every node's statistics (`graphssl_alln`),
>   liblinear}, L2 / C chosen on the standard validation set. Added because our probe standardizes
>   with the training rows, which K per class cannot estimate (smoke run below). Also reported: the
>   same with a validation set of K per class drawn from the pool ("small", no rule).
> - *Rule.* D_gK = mean over the eight GCN objectives of mean over i of (accuracy of seed i on draw i
>   − accuracy of Â²X on draw i). 𝒦 = the budgets at which at least 4 of the 7 graphs favor
>   pretraining. If 𝒦 is empty, C10 extends to 1–20 labels per class. Otherwise C10 is stated for the
>   standard budgets and the paper reports that with K ∈ 𝒦 labels per class the average pretrained
>   GCN exceeds Â²X; then, for each K ∈ 𝒦, the same test against PCA-256 of Â²X: if at least 4 of 7
>   graphs still favor pretraining, the low-label advantage is attributed to pretraining, otherwise
>   to the dimension (a label-free 256-d compression of Â²X recovers it).
> - *Reported, no rule:* the same for GIN and the Transformer; the gain over the untrained encoder per
>   K (both statistics); models above Â²X per K; the small-validation variant.
> - *Seen before fixing this rule:* a smoke run on Cora (draws 0–2, K ∈ {1, 5, 20}, standard
>   validation): Â²X 41.5 / 71.4 / 81.4 (liblinear; ours 21.5 / 46.0 / 68.7, which motivated
>   `graphssl_alln`), PCA-256 of Â²X 54.2 / 70.9 / 81.2, raw X 26.5 / 41.3 / 61.5; GCN GraphCL seeds 0 and
>   1 and DGI seed 2 at K = 1: 63.1 / 54.7 / 59.3, untrained GCN seed 0: 40.9 (valsel of the probes
>   then available). The PCA attribution was planned before the smoke run.
> - *Cost.* Probes only, Mac CPU: about 2,300 rows × 5 budgets × 2 validation sets × 3 probes.
>
> ### E10: heterophilous graphs
>
> - *Design.* Roman-empire, Amazon-ratings (accuracy) and Minesweeper (ROC-AUC) of Platonov et al.
>   (ICLR 2023), as PyG distributes them; their split 0 is the standard split, their 10 fixed splits
>   the split check. E1's shared protocol unchanged: 8 objectives × GCN, GIN, Transformer × 10 seeds,
>   plus the untrained encoder (`--epochs 0`), models saved (`models_e10*`), results in
>   `benchmarks/paper/e10/`. No supervised references (Platonov et al.'s are cited). Not run, for
>   cost, decided from timings before any score: Questions (GraphCL's and AFGRL's O(N²) cost on its 49k
>   nodes, 9 s per GraphCL step on the A2, equals the other graphs together) and Tolokers (1M edges:
>   DGI with the Transformer does not fit the A2's 15 GB even alone, the other Transformer objectives
>   need 8–10 GB, so the graph would hold the GPU alone for about 10 h; on the Mac GPU about 46 h).
> - *Devices.* All three graphs train on the VM's A2, one stream per graph.
> - *Scoring.* `compare_probes.py`: rows raw X, ÂX, Â²X, [X, ÂX, Â²X] side by side (a linear probe on it
>   fits any polynomial filter of degree 2, low- or high-pass), the untrained and trained encoders;
>   ours and liblinear on split 0 (valsel), ours on the 10 fixed splits; then ours with graph
>   statistics for every encoder.
> - *Reference.* R* = the input row among {X, Â²X, [X, ÂX, Â²X]} with the best valsel validation score,
>   per graph.
> - *Rule Q1 (C10 beyond homophily).* D1 = mean over the eight GCN objectives of (seed-mean test score
>   − Â²X). If at least 2 of the 3 graphs favor pretraining, the paper states that C10 does not extend
>   to heterophilous graphs (as its scope sentence already says); otherwise that it holds there too.
> - *Rule Q2 (does pretraining add beyond parameter-free filtering).* For each backbone b, D2_b = mean
>   over the eight objectives with b of (seed-mean test score − R*). If for some backbone at least 2 of
>   3 graphs favor pretraining, the paper states that pretraining adds beyond the best parameter-free
>   filter with that backbone; otherwise that no backbone's average objective exceeds a linear probe on
>   [X, ÂX, Â²X].
> - *Reported, no rule:* the gain over the untrained encoder per backbone with running and graph
>   statistics; the best objective per backbone; the 10 fixed splits; ÂX.
> - *Seen before fixing this rule:* the dataset statistics; per-step timings (no score of any trained
>   or untrained encoder); the input rows of Tolokers in a smoke run (ROC-AUC, ours / liblinear: raw X
>   71.2 / 71.4, ÂX 73.0 / 71.9, Â²X 74.3 / 72.5, [X, ÂX, Â²X] 77.8 / 77.9). Platonov et al.'s published
>   results (e.g. GCN 73.7 / 48.7 / 89.8 / 83.6, an MLP 65.9 / 45.9 / 50.9 / 72.9).
> - *Cost.* From the A2 timings: about 10 h per graph for Roman-empire and Amazon-ratings, 4 h for
>   Minesweeper, GraphCL half of it.
>
> ### E11: joint tuning per objective
>
> - *Design.* GCN, the six datasets, the eight objectives. `benchmarks/e11_search.py plan` draws once,
>   with seed 20261126, 16 configurations per objective from a joint space (width 128/256/512, the
>   range of the published configurations of GRACE, BGRL and DGI; depth
>   1/2/3, normalization batch/layer/none, dropout 0/0.2, AdamW lr log-uniform 1e-4–1e-2, weight decay
>   log-uniform 1e-6–1e-3, 100/300/1,000 steps, edge-drop U(0, 0.7) and feature-mask U(0, 0.5) for the
>   augmentation-based objectives, and each objective's own hyperparameters), plus the shared protocol
>   as configuration c00: `e11/configs.json`, committed with this rule. The same 17 configurations
>   for every dataset. Views stay symmetric; the encoder stays a GCN.
> - *Selection (validation only).* Stage 1: every configuration, seed 100, our probe on the standard
>   validation set. Stage 2: the three best, seeds 101–102; the best mean validation accuracy over
>   seeds 100–102 is selected (ties: lower id). Final: the selected configuration with seeds 0–4 (as
>   E3), models saved (`models_e11/`), scored with ours and liblinear (valsel) on the standard split.
> - *Rule.* D_tuned = mean over the eight tuned objectives of (5-seed mean test accuracy − Â²X), valsel,
>   per dataset. If no dataset favors pretraining, C10 holds under per-objective joint tuning. If 1–3
>   datasets do, C10 is stated for the shared protocol and the tuned exceptions are named. If 4 or more
>   do, C10 is withdrawn as a general statement and kept only for the shared protocol.
> - *Reported, no rule:* tuned objectives above Â²X; Â^K X with K ∈ {1, 2, 3} chosen on validation as the
>   reference; the selected configurations; the lift over c00 on the same device.
> - *Devices.* PubMed, Coauthor CS, Amazon Computers on the A2; Cora, CiteSeer on the Mac CPU (3
>   threads); Amazon Photo on the Mac GPU. One device per dataset. A step that fails (e.g. out of GPU
>   memory beside the other streams) is rerun; the selection waits for it.
> - *Seen before fixing this rule:* every result of E1–E8 on these datasets; per-step timings. A first
>   draw with widths 256/512/1,024 was preflighted (3-step runs, no score read) and replaced before
>   any real run: width 1,024 ran out of the A2's memory on Amazon Computers beside the other streams.
> - *Cost.* 28 runs per objective and dataset (17 + 6 + 5), 467 steps on average: about 12 h of A2 for
>   PubMed and Coauthor CS each, 8 h for Amazon Computers; a few hours of Mac for the rest.

## Published results under their own protocols (E12)

Commit `e6338f0`, 2026-12-09 04:44 UTC. One sentence of personal notes is replaced by
"[omitted]".

> ## E12: published results under their own protocols (added 2026-12-09, fixed before its runs)
>
> *Why.* The arXiv version (2611.39861, 29 Nov) compares Â²X with this study's implementations. The
> first objection of a reader who knows the literature: published results are higher (GraphMAE and
> CCA-SSG 84.2, MVGRL 86.8 on public Cora against Â²X 82.0), so the negative D could be a property
> of this study's recipe, not of graph SSL. The second: whether the measurement findings (the probe
> moves a reference far more than a trained encoder) change any published comparison. [omitted] Nothing in E1–E11 is rerun or changed.
>
> | | Objection | Test | Changes the paper if |
> |---|---|---|---|
> | E12a | "published methods beat Â²X; your D is about your implementations" | each paper's own reported result against Â²X scored with that paper's own evaluation protocol | most published results exceed Â²X under their own protocols |
> | E12c | "use the official code" | the official code of DGI, GraphMAE and CCA-SSG retrained, AFGRL's released embeddings; both sides scored with the paper's probe and with valsel | the strongest official recipes exceed Â²X with a regularized probe on both sides |
>
> *Papers and cells (E12a).* Eight node-level papers with a frozen linear evaluation on datasets of
> this study; for each, its own method as printed in its own table (read from the PDFs on 9 Dec):
> DGI (ICLR'19, Table 2) Cora / CiteSeer / PubMed 82.3 / 71.8 / 76.8; MVGRL (ICML'20, Table 2)
> 86.8 / 73.3 / 80.1; GRACE (2020, Table 1a) 83.3 / 72.1 / 86.7; GCA (WWW'21, Table 3, the best of
> its three variants per dataset, as the paper bolds) WikiCS / Computers / Photo / CS 78.35 / 87.85 /
> 92.53 / 93.10; BGRL (ICLR'22, Table 3) 79.98 / 90.34 / 93.17 / 93.31; CCA-SSG (NeurIPS'21, Tables 2
> and 3) Cora / CiteSeer / PubMed / Computers / Photo / CS 84.2 / 73.1 / 81.6 / 88.74 / 93.14 /
> 93.31 (its CS encoder is an MLP); GraphMAE (KDD'22, Table 1) 84.2 / 73.4 / 81.1; AFGRL (AAAI'22,
> Table 2) WikiCS / Computers / Photo / CS 77.62 / 89.88 / 93.22 / 93.27. 30 cells. Not included:
> Coauthor Physics and ogbn-arxiv (not datasets of the study), results a paper copied from another.
>
> *Protocols π_p (from the official code, read on 9 Dec; commits in `e12/README.md`).*
> - DGI: public split; features row-normalized; logistic regression = linear layer, Xavier weight,
>   zero bias, Adam lr 0.01, no weight decay, 100 full-batch steps, test at the last step; 50 fits.
> - MVGRL: as DGI with 300 steps and weight decay 0.01 on CiteSeer (0 elsewhere); 50 fits.
> - GRACE: features row-normalized; embeddings L2-normalized per row; 10% of the nodes for training
>   and 90% for test (`train_test_split`, no stratification, no validation set); one-vs-rest liblinear,
>   C ∈ 2^-10 … 2^9 by 5-fold cross-validation on the training nodes; accuracy (= micro-F1).
> - GCA: features row-normalized; random 10/10/80 split (permutation, no stratification), WikiCS its
>   20 public splits; linear layer, Xavier weight, zero bias, Adam lr 0.01, no weight decay, 3,000
>   steps (WikiCS 800), validation every 20 steps, test at the best validation (strict).
> - BGRL: features row-normalized (WikiCS: then standardized per column, population std); embeddings
>   L2-normalized per row; 20% of the nodes for training and 80% for test, splits drawn in sequence
>   from `RandomState(1)`; one-vs-rest liblinear, C ∈ 2^-10 … 2^10 by 5 × `ShuffleSplit(test_size=0.5)`
>   on the training nodes, refit on all of them; WikiCS: its 20 public splits, C on validation (strict).
> - CCA-SSG: public split (Planetoid, row-normalized as DGL distributes it); Amazon and Coauthor raw
>   features, random 10/10/80 split; linear layer (PyTorch default init), Adam with the README's lr2 /
>   wd2 per dataset (Cora 1e-2 / 1e-4, CiteSeer 1e-2 / 1e-2, PubMed 1e-2 / 1e-4, Computers 1e-2 /
>   1e-4, Photo 1e-2 / 1e-4, CS 5e-3 / 1e-4), 2,000 steps, test at the best validation (strict).
> - GraphMAE: public split, row-normalized (DGL); linear layer (default init), Adam lr 0.01 with
>   weight decay 1e-4 (Cora, PubMed) / 1e-2 (CiteSeer), 300 steps; the test accuracy at the best
>   validation step (ties: the later step), "early-stopping" in its code. Its code also prints the
>   last step's accuracy and the paper does not say which it reports: the best-validation one is used
>   for the rule, the other is reported.
> - AFGRL: Amazon and Coauthor raw features, WikiCS row-normalized; 20 random splits (80% test, 10%
>   validation, the rest training; `np.random.seed(0)`), WikiCS its 20 public splits; linear layer,
>   Xavier weight, zero bias, Adam lr 0.01, weight decay 1e-5, 100 steps, test at the last step.
>
> Random-split protocols are scored on 20 splits; fits that depend on a random initialization use
> seeds 0–49 (DGI, MVGRL) or 0–19 (CCA-SSG, GraphMAE). Â²X = Â²X with Â = D̃^-1/2 (A + I) D̃^-1/2 on
> the protocol's preprocessed features (K = 2 as in the study), followed by the protocol's own
> treatment of embeddings (row L2 normalization for GRACE and BGRL).
>
> *Rule E12a.* M_pd = R_pd − A_pd, with A_pd the mean test accuracy of Â²X under π_p on dataset d. A
> cell favors the published method when M_pd ≥ 1.0 (the study's margin; R is a published mean, so no
> interval). F = number of the 30 cells that favor it.
> - F ≤ 10: the paper states that C10 extends to most published results: under their own evaluation
>   protocols, at most a third of them exceed fixed two-step propagation by one point.
> - 11 ≤ F ≤ 19: the paper states that published results split, names the cells that exceed Â²X, and
>   states that the reference decides the reading of published results as well.
> - F ≥ 20: the paper states that most published results exceed Â²X under their own protocols; C10
>   is stated for this study's shared and tuned recipes only, in the abstract and the introduction.
>
> *Rule E12c.* Official code at the pinned commits, its own hyperparameters (DGI `execute.py`,
> GraphMAE `configs.yml`, CCA-SSG README commands), Cora / CiteSeer / PubMed public split, seeds 0–9,
> CPU. Saved for each seed: the embeddings of the trained model and of the same model before any
> update. Planetoid graphs are built from the same Planetoid files PyG reads (DGL's server was
> unreachable on 9 Dec), with DGL's preprocessing (row-normalized features); patches limited to data
> loading, seeding, device and saving embeddings, listed in `e12/README.md`. Each embedding is scored
> with the paper's own probe π_p and with valsel (the study's rule: ours or liblinear, chosen on the
> public validation set; ties: ours); Â²X of the same row-normalized features likewise.
> D_off(m, d) = mean over seeds of (valsel accuracy of m − valsel accuracy of Â²X); 95% interval from
> 2,000 seed resamples (seed 0). A graph favors m when D_off ≥ 1.0 and the lower bound > 0. If, for
> GraphMAE or for CCA-SSG, at least 2 of the 3 graphs favor it, the paper states that the official
> implementation of that method exceeds Â²X by at least one point with a regularized probe on both
> sides on those graphs, and restricts C10 to this study's shared and tuned recipes in the abstract
> and the introduction. Otherwise it states that, with a regularized probe on both sides, the
> official implementations of the strongest published Planetoid recipes do not exceed Â²X by one
> point on most of the three graphs.
>
> *Reported, no rule (E12b and the rest of E12c).*
> - Δ_pd = Â²X under valsel on the same splits − Â²X under π_p, for every cell whose protocol has a
>   validation set (all but GRACE and BGRL, whose probes are already regularized liblinear fits):
>   how much a published probe moves the fixed reference. Also raw X under π_p and under valsel.
> - Calibration against the baselines the papers computed themselves: raw features under π_p (DGI
>   47.9 / 49.3 / 69.1; GRACE 64.8 / 64.6 / 84.8; GCA 71.98 / 73.81 / 78.53 / 90.37), DGI's Random-Init
>   (69.3 / 61.9 / 69.6) with the official untrained DGI encoder, BGRL's Random-Init (78.95 / 86.46 /
>   92.08 / 91.64) with its GCN (GCNConv → BatchNorm, momentum 0.01 → PReLU; [256, 128] on Amazon,
>   [512, 256] on CS and WikiCS; 20 initializations, evaluation mode). A protocol matches a reported
>   baseline when the two are within 2.0 points; F is also reported without the papers that computed
>   baselines of their own and match none of them (papers without such a baseline stay in).
> - M under valsel (R_pd − Â²X under valsel) wherever valsel is defined.
> - E12c: the reproduction gap (π_p mean of the official runs − R); the training gain G and the
>   advantage over Â²X under π_p and under valsel for DGI, GraphMAE and CCA-SSG; AFGRL's released
>   embeddings (Computers, CS) under π_AFGRL and valsel on its 20 splits, against Â²X likewise.
> - Not run, decided now: MVGRL's official code (dense diffusion; PubMed needs subgraph sampling;
>   its Cora number was not reproduced by the CCA-SSG and GraphMAE authors, 83.5); the official code
>   of GRACE, GCA and BGRL (E12a already scores their protocols; GRACE's and BGRL's probes are
>   regularized).
>
> *Seen before fixing this rule:* the published tables and the official evaluation code listed above;
> from E6, Â²X and raw X on the study's binary features under adam100 / adam5000 / liblinear / ours
> (public split and random split 0; e.g. Â²X on Cora 77.2 / 78.5 / 82.0 / 71.5), which Claude used on
> 9 Dec to argue for this experiment (DGI's published margin over Â²X would be +5.1 / +8.2 / +1.2
> under its own probe on binary features); the DGL install check (a three-node graph). No score of
> any E12 row and no official run.
>
> *Cost.* E12a/b: CPU, minutes per protocol except BGRL's and GRACE's cross-validated liblinear on
> Coauthor CS (about an hour). E12c: CPU, DGI and CCA-SSG minutes per seed, GraphMAE about 2–3 min per
> seed on Cora and 5–10 on PubMed. Mac CPU, thermal state watched.

**Correction before scoring** (commit `c48d282`, 2026-12-09, with the scoring code; at that commit
no AFGRL cell had been scored, and the only E12 numbers computed were a two-split preflight of
the DGI, MVGRL, GRACE and GCA cells and AFGRL's released embeddings under its own protocol, used
to check the re-implementation). As committed in PLAN.md:

> π_AFGRL above says "WikiCS row-normalized". Reading AFGRL's `data.py` again while
> re-implementing it: the `NormalizeFeatures` transform is passed to the PyG dataset object, but the
> code saves and later loads `dataset.data`, which a PyG transform never touches, so AFGRL's WikiCS
> features are the raw ones. The cell AFGRL / WikiCS is scored as the code does (raw features); the
> reading of the rule's text (row-normalized) is scored too and reported next to it, with whether
> the cell's verdict differs. Nothing else in the rule changes. Also fixed by reading the code, not
> by any score: the row normalization of every protocol is PyG's `NormalizeFeatures` as it was in
> the official environments (PyG <= 2.0.0: `x / max(row sum, 1)`), which equals today's version on
> the non-negative features of every dataset but WikiCS; where the official code draws an unseeded
> split or classifier, the seed used is listed in `benchmarks/paper/e12/README.md`.

## Random splits under the probe rule of the comparison (E13)

Commit `7bfafe4`, 2026-12-09 07:27 UTC. One sentence of personal notes is replaced by
"[omitted]".

> ## E13: the random splits under the probe rule of the comparison (added 2026-12-09, fixed before its runs)
>
> *Why.* The comparison with Â²X (C10) uses the standard splits and, for every representation, the
> regularized probe better on validation (valsel: ours or liblinear). The only random-split numbers
> in the paper use our probe alone, and under it the average GCN objective is ahead of Â²X on Cora
> (+4.2) and CiteSeer (+7.1) in 10 of 10 random 10/10/80 splits (Appendix "What the existing
> alternative splits support"). A reader can therefore object that D < 0 is a property of the public
> Planetoid splits. The probe is the other difference: on the public split our probe alone gives
> D = +8.5 on Cora and +19.5 on CiteSeer, valsel −1.9 and −5.5, because our probe scores the sparse
> propagated word features low. Both differences change at once in the existing numbers. E13
> changes only the probe: the same models, the same ten random splits, scored with valsel. [omitted]
>
> | | Objection | Test | Changes the paper if |
> |---|---|---|---|
> | E13 | "D < 0 rests on the public splits" | the ten random 10/10/80 splits of E2, every GCN model of E1 and Â²X rescored with valsel | random splits favor pretraining on one or more of the seven graphs |
>
> *What is scored.* The seven graphs of E9: the six main graphs and WikiCS. Models: the GCN
> checkpoints of E1 (eight objectives × ten seeds; WikiCS: those of E6) and their untrained encoders
> (ten seeds), with the BatchNorm statistics they hold (as in every main table); rows: raw X and
> Â²X (K = 2, the definition of E6). Splits: the ten random 10/10/80 splits of E2, seeds 0–9,
> generated by `compare_probes.py --random-splits 10` as before (split 0 of the Amazon and Coauthor
> graphs is their standard split). On every split, our probe and liblinear are fitted to every row,
> and valsel takes the one with the higher validation accuracy (ties: ours). Command, per graph:
> `compare_probes.py --dataset <D> --protocols graphssl liblinear --random-splits 10
> --split-protocols graphssl liblinear --raw-features --propagated 2 --checkpoints <GCN models and
> untrained GCNs>`, output `benchmarks/paper/e13/probes/<D>/`. Laptop CPU, default thread count,
> one graph at a time, from a clean worktree at the rule's commit. Not included: arxiv-year (no
> liblinear on ogbn-arxiv for cost; its D is already positive, +3.1, and stated as the exception),
> GIN and Transformer (C10 is a statement about the GCN).
>
> *Rule E13.* D_s = mean over the eight objectives of (mean over the ten seeds of their valsel test
> accuracy on split s) − valsel test accuracy of Â²X on split s; D = mean of D_s over the ten splits.
> 95% interval: 2,000 draws (numpy `default_rng(0)`); each draw resamples the ten split indices and,
> independently, the ten seed indices (the eight objectives of a seed stay together). A graph favors
> pretraining when D ≥ 1.0 and the lower bound > 0 (the study's margin). Over the seven graphs:
> - none: the paper states that, under the same probe rule, the comparison holds on the random
>   splits of all seven graphs, and that the random-split differences under our probe alone come
>   from that probe;
> - one to three: the comparison is stated for the standard splits; the graphs where the random
>   splits favor pretraining are named in the abstract and in Section 3;
> - four or more: the paper states that on random splits pretraining is ahead on most graphs, and
>   the comparison is stated for the standard splits only, in the abstract and the introduction.
>
> The analysis is `benchmarks/analyze_e13.py`, committed with this rule. Before any E13 score it was
> checked on the archived random splits with our probe alone, where it reproduces
> `analysis/attribution/split_sensitivity.csv` exactly on the seven graphs (numbers already in the
> paper).
>
> *Reported, no rule.* Per graph: the number of splits with D_s > 0; D under each probe alone; the
> training gain G under valsel; raw X; how often valsel picks liblinear for Â²X. Reproduction checks:
> the standard-split valsel scores of this run against E6's (same models, same probes; a difference
> is reported, not corrected), and split 0 of the Amazon and Coauthor graphs against their standard
> split.
>
> *Seen before fixing this rule:* every number of the paper, including the random-split differences
> under our probe alone for the seven graphs and arxiv-year (mean, range, splits above zero: Cora
> +4.2, CiteSeer +7.1, PubMed −0.8, Computers −0.6, Photo −0.7, Coauthor CS 0.0, WikiCS −0.5); the
> standard-split valsel results (E6); E9's label budgets, which already pair valsel with other
> training sets (1–20 labels per class, standard validation and test sets). No liblinear fit and no
> valsel score on any random split of any graph.
>
> *Cost.* About 900 checkpoint × split pairs per graph (90 checkpoints × 10 splits), two probes each, plus the standard split.
> A timing preflight after the commit (two checkpoints per graph, output discarded unread) sets the
> schedule. Laptop CPU, thermal state watched.

### Correction to the E13 record, before any E13 score was read

Added to PLAN.md on 2026-12-09, after the rule's commit and before any E13 result was read; the
rule above is unchanged.

> *Correction to "Seen before" (9 Dec, written before any E13 score was read; the rule is
> unchanged).* The last sentence above is wrong. Before the rule was committed (07:27 UTC), Claude had
> read valsel scores of Â²X and X on random 10/10/80 splits from E12: the E12 smoke run (05:36 UTC;
> GCA's protocol on Amazon Computers, Amazon Photo and Coauthor CS, with fewer splits than the full
> run) and the full E12 reference cells of CCA-SSG on Amazon Computers and Amazon Photo
> (06:43 UTC). These are other random splits (GCA's and CCA-SSG's own permutations, not E2's) and
> contain no encoder; under valsel Â²X scored 89.4 / 93.2 / 93.6 on GCA's splits and 89.9 / 93.1
> on CCA-SSG's, close to its standard-split scores (89.5 / 92.8 / 93.1). No E13 score had been
> produced or read; the first E13 files (Cora, CiteSeer, written 08:14 and 08:24 UTC) were checked
> for provenance only.

## What moves the baselines (E14)

Added to PLAN.md on 2026-12-10, committed before any E14 run.

> ## E14: what moves the baselines (added 2026-12-10, fixed before its runs)
>
> *Why.* An internal review of the TMLR draft (10 Dec) asked for two things in the section on
> measurement. (a) The probe moves the propagated features by 10.5 points on Cora and 25.5 on
> CiteSeer, but our probe and liblinear differ in several choices at once (feature map, multinomial
> vs one-vs-rest, solver, penalty grid), so the paper cannot say which choice does it; it now says
> "this does not isolate the cause". (b) The positive-scaling control that supports "size alone is
> enough" covers one setting (Coauthor CS, GCN) and three seeds, while the rule it illustrates (E7
> R3) covers nine. Both use saved models only: no SSL training.
>
> | | Question | Test | Changes the paper if |
> |---|---|---|---|
> | E14a | which probe choice moves the propagated features? | a factorial of probes with one solver and one penalty grid, on X, Â²X, the untrained and the pretrained GCNs of Cora, CiteSeer, PubMed | the outcome names the choice(s) in Section 4 (rule below) |
> | E14b | is the size of the untrained embeddings the reason across the nine many-label settings? | the norm-matching control of Appendix N.3 on every backbone × {Computers, Photo, Coauthor CS}, ten seeds | rule below |
>
> *E14a, what is scored.* Public splits of Cora, CiteSeer, PubMed. Rows: raw X, Â²X (K = 2, as
> E6), the ten untrained GCNs and the eighty pretrained GCNs of E1 (stored BatchNorm statistics, as
> every main table). Cells: feature map ∈ {none; coordinates standardized with the training nodes'
> statistics (our probe's map; zero-variance coordinates centred only); coordinates standardized
> with every node's statistics (no labels); each node's vector scaled to unit L2 norm (liblinear's
> map)} × formulation ∈ {multinomial; one-vs-rest}. Every cell: scikit-learn `LogisticRegression`,
> L-BFGS, tol 1e-6, max_iter 10,000, intercept unpenalized, float64; C ∈ 2^-10 … 2^10 chosen on
> validation accuracy (strongest penalty on ties). Anchors refitted on the same embeddings: our
> probe (`graphssl`) and `liblinear` (compare_probes.py). Script `benchmarks/e14_measurement.py
> factorial`, committed with this rule; laptop CPU.
>
> *Rule E14a.* On Â²X of graph g, Δ_g = acc(row L2, one-vs-rest) − acc(training-node
> standardization, multinomial): the two corners of the factorial that stand for liblinear and our
> probe with the common solver. For each single change from the second corner — training-node →
> all-node standardization; training-node standardization → unit-norm rows; → no map;
> multinomial → one-vs-rest — r = (acc(changed) − acc(corner)) / Δ_g. On Cora and CiteSeer:
> - every change with r ≥ 0.5 on both graphs is named in Section 4 as moving the propagated
>   features, with its share; if none reaches 0.5 on both, Section 4 says that no single choice
>   accounts for most of the gap and the choices act together;
> - if either corner differs from its anchor by more than 2 points on either graph, Section 4 also
>   says that solver and penalty details matter, and the attribution holds for the common solver.
> PubMed (gap 2.2 under the anchors) is reported, not ruled.
>
> *E14a, reported, no rule.* Per cell and graph: X, Â²X, mean U, mean T (eight objectives × ten
> seeds), D and G; the spread of Â²X and of mean T across the eight cells; selected C and training
> accuracy for Â²X; convergence of every fit.
>
> *E14b, what is scored.* Every dataset × backbone (GCN, GIN, Transformer) of E1, ten seeds, the
> eight objectives and their untrained encoder. Per seed: embeddings with stored statistics; the
> same multiplied by one positive number per representation that matches its mean node norm to the
> mean over that seed's eight pretrained representations (the rule of Appendix N.3); embeddings with
> statistics recomputed in one unlabeled pass (E7's `norm_stats="graph"`). The 100-step probe (DGI's;
> 20 initializations, as E7) on each. Our probe's gains are E7's (running statistics for the stored
> and the norm-matched embeddings: a standardizing probe is unchanged by one positive factor; graph
> statistics for the third). Script `benchmarks/e14_measurement.py scale`; laptop CPU.
>
> *Rule E14b.* E = G(100-step) − G(our probe), averaged over the nine many-label settings
> (Computers, Photo, Coauthor CS × three backbones) for each condition; R = (E_stored − E_norm) /
> (E_stored − E_graph).
> - R ≥ 0.5: Section 4 says that, across the nine settings, multiplying each embedding by one
>   positive number removes most of what recomputing the statistics removes;
> - R < 0.5: Section 4 keeps the statement for Coauthor CS (GCN) only and says that across the nine
>   settings rescaling removes less than half of it.
>
> *E14b, reported, no rule.* Per setting: U and T under the 100-step probe in the three conditions;
> the settings where rescaling removes less than half; the ten-seed Coauthor CS GCN numbers (they
> replace the three-seed group of Figure 3); the three citation graphs (few labels: a different
> failure, E7); this run's stored-statistics 100-step gains against E7's (reproduction).
>
> *Seen before fixing these rules:* every number of the paper; E6's per-protocol scores (Â²X on
> Cora: our probe 71.5, liblinear 82.0, 100-step 77.2, 5,000-step 78.5; CiteSeer 46.8 / 72.3);
> E9's scores at 20 labels per class with all-node standardization (our probe's map with every
> node's statistics, L-BFGS, our penalty grid): Â²X on Cora 77.1 (our probe 69.1, liblinear 80.9
> in that run), CiteSeer 61.2 (45.0, 72.4), PubMed 75.1 (74.5, 76.7) — so all-node standardization
> is expected to recover more than half of the gap; E7's per-setting gains under both statistics
> (mean extra gain 6.4 → 0.6 over the nine); the three-seed scale control (9.60 → 1.24). Not seen:
> any one-vs-rest fit without row normalization, any row-normalized multinomial fit, any fit with
> the common solver, any norm-matched fit outside Coauthor CS GCN seeds 0–2.
>
> *Cost.* E14a about 15,000 small fits per graph; E14b 1,620 representations × (two extractions +
> 60 short fits). A preflight after the commit (timing only; its scores are deleted unread).
