# Evaluation Study

Self-supervised pretraining is meant to give graph neural networks better node representations.
Better than what? GraphSSL is the instrument of a controlled study of that question: eight
self-supervised objectives pretrain three backbones on six node-classification graphs with one
shared recipe, and every frozen representation is scored by linear classifiers next to two
baselines that need no pretraining, the same network with random weights and the node features
averaged over the graph (Â²X, the features of SGC). The extended manuscript is in `paper_arxiv/`
in the repository.

![Raw features, the untrained GCN, the pretrained GCNs and the propagated features of Cora on one accuracy line](https://raw.githubusercontent.com/Simocop7/graphssl/main/benchmarks/paper/figures/fig_cora_line.png)

On Cora a GCN with random weights scores 73.2%. Pretraining the same network raises it to 80.1%
on average over the eight objectives, a gain of 6.85 points. Averaging each paper's word features
with those of its citation neighbors, twice, scores 82.0% and trains nothing. The pretrained
network is better than random and worse than averaging. The study asks three questions:

- **Better than what?** The average pretrained GCN beats its random initialization on all six
  graphs, by 0.3 to 7.6 points, but stays below the averaged features on five of them and is not
  clearly different from them on PubMed. Tuning each objective puts pretraining ahead only on PubMed; the official code of
  GraphMAE and CCA-SSG, stronger recipes than the study's, is ahead on Cora and PubMed. Ten
  random splits of each graph put the study's pretraining ahead nowhere.
- **Measured how?** The baselines are the fragile end of each comparison: changing how a
  representation is scored moves them by 7.8 to 25.5 points and the pretrained networks by less
  than half a point. An untrained network has never measured the averages its normalization
  layers use; recomputing them, with every weight fixed, cuts the gain a common evaluation reports
  on Coauthor CS from 9.5 to 1.8 points.
- **Does the winner transfer?** Rankings of the eight objectives agree across classifiers
  (median Kendall τ 0.93) far more than across backbones (0.57, as low as 0.21).

## Design

- **Eight objectives from six families**: mutual information (DGI), contrastive learning with
  negatives (GraphCL, which at the node level coincides with GRACE), bootstrapping without
  negatives (BGRL, AFGRL), redundancy reduction (VICReg, Barlow Twins), self-distillation
  (GraphDINO) and masked feature reconstruction (GraphMAE).
- **Three backbones**: a 2-layer GCN, GIN and graph Transformer (256 units, batch norm).
- **Six datasets**: Cora, CiteSeer and PubMed (public split), Amazon Computers, Amazon Photo and
  Coauthor CS (a random 10/10/80 split as the standard one); and **ogbn-arxiv**, trained with
  neighbor sampling, also scored on its publication-year labels (arxiv-year), which neighbors
  rarely share.
- **One shared, untuned protocol**: 300 full-batch steps, AdamW (lr `5e-4`), edge dropping and
  feature masking, 10 seeds (3 on ogbn-arxiv). It compares objectives at equal budget; the
  experiments below measure what that choice costs.
- **Train once, evaluate many ways.** Every model is saved. SSL training never sees a label, so
  the same embeddings are scored again with the linear probes of four public codebases (100 or
  5,000 Adam steps, liblinear, and `LogRegEvaluator`, which standardizes the embeddings and
  chooses its L2 penalty on validation), with kNN, and on ten random splits.
- **Three references for every number**: the same encoder left **untrained** (same architecture
  and seed, scored identically), logistic regression on the **raw features**, and logistic
  regression on the features **propagated twice over the graph** (Â²X, the features of SGC),
  which trains nothing. Raw → Â²X is what the graph adds without parameters; Â²X → untrained is
  what random weights keep of it; untrained → trained is what the objective adds.

| Experiment | What varies | Levels |
|---|---|---|
| E1 | objective × backbone | 8 objectives, untrained encoder, 2 supervised references; 3 backbones; 6 datasets and ogbn-arxiv |
| E2 | probe × split × labels | 4 published linear probes, 3 controls, kNN; standard and 10 random splits; arxiv-year |
| E3 | optimizer × learning rate | AdamW and SGD, 5 learning rates each; every backbone on Cora and CiteSeer, GCN on the Amazon and Coauthor graphs |
| E4 | training step | 14 evaluations between step 0 and 300, in three optimizer cells (Cora, CiteSeer) |
| E5 | training budget | 300 against 3,000 steps (GCN on Cora and the Amazon and Coauthor graphs; GIN and Transformer on Cora) |
| E6 | reference without parameters | raw X, ÂX, Â²X and the first 256 principal components of Â²X, under the probes of E2, on every dataset; WikiCS, used nowhere else, as an out-of-sample test (E1 and E2 there) |
| E7 | normalization statistics | every model of E1 on the six datasets and ogbn-arxiv evaluated with the statistics its batch-norm layers hold and with statistics recomputed from one pass over the graph |
| E8 | input features | row-normalized instead of raw features; GCN, Cora, CiteSeer, PubMed, 5 seeds |
| E9 | training labels | the saved models refit with 1, 2, 5, 10 and 20 labels per class, on the six datasets and WikiCS |
| E10 | heterophilous graphs | Roman-empire, Amazon-ratings and Minesweeper: every objective and backbone, 10 seeds; the reference also includes [X, ÂX, Â²X] side by side |
| E11 | joint tuning | GCN, six datasets: 16 random configurations per objective (width, depth, normalization, dropout, learning rate, weight decay, steps, augmentations, the objective's own hyperparameters) plus the shared protocol, chosen on validation, 5 final seeds |
| E12 | published results | 30 published results of eight papers against Â²X scored with each paper's own evaluation protocol, re-implemented from its code; the official code of DGI, CCA-SSG and GraphMAE retrained (10 seeds), both sides scored with the best-on-validation probe |
| E13 | random splits | the GCN models of E1 and WikiCS and Â²X on ten random 10/10/80 splits, under the best-on-validation probe, on the six datasets and WikiCS |
| E14 | probe preprocessing; embedding scale | a factorial of linear probes (feature map × multinomial or one-vs-rest, one solver) on X, Â²X and the GCNs of the citation graphs; the 100-step probe on embeddings rescaled to a common size, every dataset and backbone, 10 seeds |
| M | — | label-free metrics of every saved model: CKA between models, effective rank, uniformity, smoothing |

Thirteen analyses had their decision rules committed before the results they apply to: the
label-free prediction test, the definitions summarizing the trajectories of E4, the rules of E3
and E5 on the Amazon and Coauthor graphs, the test of E6 on WikiCS, the rules of E7 and E8, and
those of E9 to E14. The rules are in `benchmarks/paper/PREREG.md`, verbatim.

Comparisons with Â²X score every representation with the **best-on-validation probe**: our
standardized logistic regression and liblinear are both fitted, and the one with the higher
validation accuracy is kept. Our probe standardizes each coordinate, which understates sparse
bag-of-words features (raw CiteSeer 47.5% against 62.4% with liblinear).

## Better than random, rarely better than averaging

![Pretrained GCNs minus each baseline, per graph: the shared recipe against both baselines, then against Â²X under each challenge](https://raw.githubusercontent.com/Simocop7/graphssl/main/benchmarks/paper/figures/fig_scoreboard.png)

### Under the shared recipe

![Each GCN objective and the untrained GCN minus logistic regression on Â²X, per dataset](https://raw.githubusercontent.com/Simocop7/graphssl/main/benchmarks/paper/figures/fig_propagation.png)

- **On the six datasets.** A classifier on fixed features Â²X is above the
  average GCN objective by 0.6 to 5.5 points on five datasets and close on PubMed (D = −0.17,
  joint-seed 95% interval −0.48 to +0.17), and 1.0 above on ogbn-arxiv. Over the three backbones, 16 of the 144
  trained models are above it, ten of them on Coauthor CS and Amazon Photo.
- **Optimizer, budget and normalization checks.** The average GCN objective stays below Â²X after tuning the optimizer
  and learning rate (E3: 0.7 to 2.7 points), with ten times the budget (E5: 0.6 to 2.5), with normalization statistics recomputed from
  the graph (E7: D moves by at most 0.1) and with row-normalized features (E8: 1.0, 5.0 and 0.3
  below on Cora, CiteSeer and PubMed); E7 and E8 have rules fixed before their runs. Without
  GraphDINO the difference on PubMed is +0.2 points. A GCN trained on the labels does no better (2.8 below to
  0.1 above), as SGC found with labels.

### What would change the verdict?

![Pretrained minus fixed-feature scores under joint tuning, fewer labels and heterophily; the top panel distinguishes objective averages from a validation-selected method](https://raw.githubusercontent.com/Simocop7/graphssl/main/benchmarks/paper/figures/fig_stress_tests.png)

Each objection to the comparison became a test with a decision rule fixed before its run:
tuning each method, fewer labels, a new graph, random splits and published results. A graph favors pretraining under these rules when its objective-average
advantage is at least one point with a 95% interval above zero. Aggregate rules count how
many graphs meet that criterion; they do not turn smaller or uncertain differences into zero.

- **Tuning each objective (E11).** A joint random search per objective, chosen on validation alone,
  moves the average GCN objective toward Â²X on every dataset. It reduces the gap on Cora and
  Coauthor CS to 0.01 points, with intervals spanning zero, and crosses it only on PubMed, by 1.35 points (interval
  1.26 to 1.44), with seven of eight objectives above. CiteSeer stays 2.4 points below. One dataset
  of six: by the rule, the comparison holds for the shared protocol and PubMed is named as the
  exception. Individual tuned objectives exceed the reference on five of six graphs; the best
  observed margins of 1.7 points on Cora and 3.0 on PubMed are descriptive test maxima, not
  results of an objective selected on validation. The search lifts the weakest objectives most (GraphDINO on Cora +5.4 points, GraphCL
  +1.6).
- **Fewer labels (E9).** With one label per class Cora favors pretraining by 8.7 points and Coauthor
  CS by 2.0, but no budget from 1 to 20 labels per class reaches the four of seven graphs the rule
  required. This aggregate result does not negate those dataset-specific advantages, and it is not an equivalence test.
- **A new graph (E6).** This comparison was made after the results of the six datasets were
  known, so it was tested on WikiCS, a seventh dataset with dense features, under a rule fixed
  before its runs: the comparison would be restricted to the six datasets if the average GCN
  objective were at least one point above Â²X. It is 0.8 points below (95% seed-bootstrap
  interval −0.9 to −0.8), and none of the 24 trained models of the three backbones is above Â²X.
  The verdict holds under our probe, liblinear and the ten random splits; only the 100-step
  probe reverses it, because it fits Â²X poorly (74.4%).
- **Random splits (E13).** Rescored on ten random 10/10/80 splits of each graph with the same
  best-on-validation probe, the average GCN objective is behind Â²X on all seven graphs, by 0.5
  to 4.4 points, every interval below zero: by the rule fixed before the runs, the comparison
  holds on random splits. With our probe alone the same splits had put pretraining ahead on Cora
  and CiteSeer; the probe made that difference, not the split.
- **Published results (E12).** Under each paper's own evaluation, 18 of 30 published results of
  eight methods beat Â²X scored the same way: by the rule fixed before any score, the published
  record is split. Retrained from the official code (ten seeds) and scored with the
  best-on-validation probe on both sides, GraphMAE and CCA-SSG are at least one point ahead of Â²X
  on Cora (3.1 and 2.7) and PubMed (1.1 each), and DGI on Cora (2.3); none is ahead on CiteSeer.
  By the rule, the comparison with Â²X describes the study's shared and tuned recipes, not every
  published recipe.

The [retrospective controls](https://github.com/Simocop7/graphssl/tree/paper-release-2026-12-10/benchmarks/paper/attribution)
select one tuned objective using search validation only, then evaluate five separate training
seeds on the same labeled split. It exceeds Â²X on Cora (+1.72), PubMed (+1.68) and Coauthor
CS (+0.46). Selecting a common fixed-feature family on validation removes the CS advantage
(−0.89); the Cora and PubMed advantages remain. On arxiv-year, concatenating raw and propagated
features raises the reference from 39.0% to 41.6%, leaving the original pretrained mean
about 0.5 points ahead. These additions do not change the original decision rules.

### Where averaging is the wrong baseline

- **Heterophily benchmarks (E10).** On Roman-empire, Â²X falls to 44.8%, 20 points
  below the raw features, so the reference is the best of X, Â²X and [X, ÂX, Â²X] on validation; a
  linear probe on the side-by-side features reaches 76.0% there. No backbone's average objective is
  ahead of the selected reference by a point on any of the three graphs. On Amazon-ratings
  the selected features are Â²X; the other two select the concatenation. The Transformer on Minesweeper is
  0.44 ROC-AUC points ahead (95% interval 0.40 to 0.47). This positive difference is below the prespecified one-point margin. Its untrained Transformer scores 90.3, above the pretrained mean of 89.8. Against Â²X alone only Roman-empire favors the GCN objectives (+1.4).
  On these graphs the sign of the GIN's training gain depends on the normalization statistics:
  −13.7 points on Roman-empire with the statistics the models hold, +10.3 with statistics recomputed
  from the graph (E7's intervention).
- **Not on labels that neighbors share less often.** On the publication years of ogbn-arxiv the
  untrained GCN is 0.7 points above Â²X and every GCN objective 2.8 to 3.4 points above it.

## Measured how? The evaluation moves the baselines far more than the pretrained models

![How far each score moves when only its measurement changes: the baseline of each comparison against the pretrained GCNs](https://raw.githubusercontent.com/Simocop7/graphssl/main/benchmarks/paper/figures/fig_measurement.png)

- **The probe moves the propagated features.** With our probe alone, Â²X scores 71.5% on Cora and
  46.8% on CiteSeer; with the best-on-validation probe, which picks liblinear for them, 82.0% and
  72.3%. The pretrained means move by 0.1 and 0.4 points. Scored with our probe alone, pretraining
  would look 8.5 and 19.5 points ahead; with the better probe it is 1.9 and 5.5 points behind.
- **The cause is the feature map (E14a).** Refitting every representation with eight probes that
  share one solver and one penalty search (four feature maps × multinomial or one-vs-rest):
  standardizing each coordinate with the statistics of the 120 to 140 training nodes costs Â²X
  11.2 points on Cora and 26.0 on CiteSeer against liblinear's choices; no rescaling, or unit-norm
  rows, recovers nearly all of it, standardizing with every node's statistics half to two thirds,
  one-vs-rest instead of multinomial at most 3%. The pretrained means move by 0.2 to 0.5 points.
- **In published results too (E12).** The evaluations of the papers often score Â²X far below a
  regularized probe (up to 8.8 points). With the official code of DGI, GraphMAE and CCA-SSG,
  changing the probe moves Â²X by 2.2 points on average and the retrained models by 0.8, and
  scoring both sides with one probe shrinks their average margin over Â²X from 2.5 to 1.4 points.

![Mean gain under the 100-step probe against the regularized probe, per dataset and backbone](https://raw.githubusercontent.com/Simocop7/graphssl/main/benchmarks/paper/figures/fig_probe_scatter.png)

- **In both directions.** With a GCN, the 100-step probe of DGI and PyG-SSL measures an average
  gain of 1.5 points on CiteSeer, where the regularized probe measures 8.6, and 9.5 on Coauthor
  CS, where it measures 1.5. On ogbn-arxiv it finds gains of up to 22 points for GCN objectives
  that the regularized probe places at most 0.3 points above the untrained encoder; with the
  untrained encoder's normalization statistics recomputed from the graph, those gains are −3.1 to
  +1.1.
- **With few labels, unregularized probes overfit.** The 100-step probe fits the CiteSeer
  embeddings (training loss 0.03) and still scores them lower: it shrinks the gain.
- **With many labels, the inflation comes from the reference.** In eval mode an untrained encoder
  still holds the initial statistics of its batch-norm layers, so its embeddings are 5 to 290 times
  smaller than a trained model's with a GCN, and a short probe underfits them. One forward pass
  over the graph, with no gradient and no label, sets those statistics
  (`extract_embeddings(..., norm_stats="graph")`): the short probe's average excess over the
  regularized one, over the nine cells with many labels, falls from 6.4 to 0.6 points (E7, rule
  fixed in advance). Multiplying each embedding by one positive number that gives it the pretrained
  models' mean size, with the statistics untouched, brings it to 2.3: most of the effect, as the
  rule of E14b required (on Coauthor CS with a GCN, 9.5 → 1.3; less than half for the GIN on the
  Amazon graphs). The same statistics account for part of the gains of the GIN and the
  Transformer (Cora: 30.1 → 21.6 and 20.6 → 14.7 points) and for much of the kNN gains (Cora with a
  GIN: 39.5 → 19.0); with a GCN under the regularized probe nothing moves by more than 0.6.
- **The fix is three settings**: standardize the embeddings with the statistics of the training
  rows, choose the L2 penalty on the validation split, and evaluate the untrained encoder with
  normalization statistics from the graph. `LogRegEvaluator` does the first two. Fixed sparse
  features such as Â²X are the exception to the first: score them without that standardization too
  (liblinear, or the best of both on validation).

## Does the winner transfer? Across classifiers, not across architectures

![Cora accuracy of each objective under each backbone, and the agreement between rankings when the classifier or the backbone changes](https://raw.githubusercontent.com/Simocop7/graphssl/main/benchmarks/paper/figures/fig_rank_transfer.png)

- The ranking of the objectives under one backbone holds across probes (median Kendall τ 0.93
  over the linear probes) and machines, and partly across learning rates and stopping steps
  (τ 0.43 to 1.00), where GraphMAE, which peaks early and prefers a low learning rate, moves most.
- **It does not hold across backbones**: τ falls to 0.21 between two backbones, and on
  ogbn-arxiv the rankings of the GIN and the Transformer are reversed (τ = −0.79). A ranking of
  graph SSL objectives is a ranking for one backbone.
- GraphCL is the best objective in 13 of the 18 dataset–backbone cells, with a lead over the
  runner-up clear of seed noise in 8 of them, and among the best three in 17. After tuning (E3) it
  is first in three of the nine groups and among the best three in all nine.

## More results

### Representations resemble their backbone more than their objective

![Raw features, the propagated features Â²X, the untrained encoder and the eight objectives on six datasets with three backbones](https://raw.githubusercontent.com/Simocop7/graphssl/main/benchmarks/paper/figures/fig_teaser.png)

- **Most of what an encoder contributes needs no parameters.** Averaging the features twice over
  the graph (Â²X) puts logistic regression 21.8, 9.9 and 6.8 points above the raw features on
  Cora, CiteSeer and PubMed. An untrained GCN applies the same propagation with random weights in
  between and loses part of it: it is 0.9 to 13.2 points below Â²X on every dataset, though still
  above the raw features on Cora, PubMed and the Amazon graphs. An untrained GIN or Transformer
  is weaker still. (Input-feature rows are scored with the regularized probe, ours or liblinear,
  that is better on validation: ours standardizes, which understates sparse bag-of-words.)
- **The objectives repair weak feature maps more than they improve good ones.** With a GCN the
  average objective adds 6.9, 8.6 and 5.6 points on the citation graphs but only 1.4, 0.2 and 1.5
  on Amazon Computers, Amazon Photo and Coauthor CS; with a GIN, which starts 6 to 31 points
  lower, it adds 1.4 to 30.1.
- **Models resemble their backbone, not their objective.** Two models that share a backbone have
  a linear CKA of 0.43 to 0.81, two that share an objective 0.25 to 0.45, barely above two that
  share neither. It holds across random initializations, and the masked autoencoder is no
  exception. With ten times the training budget the grouping weakens below the margin fixed in
  advance: it is a property of the shared budget.
- **The backbone's share of the gain depends on the reference.** It explains 68 to 82% of the
  variance of the gain over the untrained encoder on four of the six datasets, much of it the
  distance between the untrained encoders. With the untrained encoder's normalization statistics
  recomputed from the graph (E7) that share falls on five of the six datasets (Amazon Computers 68
  → 35% on the standard split). On accuracy the objective weighs more than the backbone on
  CiteSeer and Coauthor CS.

![CKA between models that share a backbone, an objective, or neither](https://raw.githubusercontent.com/Simocop7/graphssl/main/benchmarks/paper/figures/fig_cka.png)

### The small gains hold against tuning and budget

The small GCN gains on the Amazon and Coauthor graphs are the result most exposed to "the
protocol is untuned". Two tests with rules fixed before their runs asked whether tuning the
optimizer and learning rate (E3), or ten times the training budget (E5), raises the average gain
by a point or more on any of the three graphs. Neither does: the mean change is at most 0.2
points with tuning and 0.4 with the longer budget. Where gains are large, tuning helps: on Cora
and CiteSeer it lifts the average objective by 1.0 to 7.6 points.

### ogbn-arxiv

- On ogbn-arxiv, with a GCN, no objective improves on the untrained encoder under the
  regularized probe (from 5.6 points below to 0.3 above), although a supervised GCN reaches
  71.74% in the OGB benchmark, about 2.5 points more. With a GIN seven of eight objectives gain,
  by up to 8.4 points; with the
  Transformer only AFGRL does. With the statistics the models hold, the probe is the largest
  factor of the gain on this graph; most of that is the untrained encoder's statistics (E7).
- On the year labels every GCN objective gains 2.0 to 2.6 points, while every GIN objective
  loses. Most of the GCN gain is the untrained encoder's normalization statistics: recomputed from
  the graph (E7), the objectives gain 0.3 points on average. A GCN beats Â²X on these labels even
  untrained.
- A published recipe can win where the shared one does not: with BGRL's own recipe for
  ogbn-arxiv (a three-layer GCN with layer normalization, 10,000 full-graph steps), GraphSSL's
  BGRL reaches 71.3% on the subject labels, above its untrained start (69.5%) and Â²X (69.2%),
  all under the regularized probe.

### Label-free metrics barely tell which objective helped

A test fixed in advance asked whether a metric computed without labels (effective rank, CKA
distance from the untrained encoder, neighbor smoothing gained, uniformity) picks the objective
that gains most. Only the CKA distance passes, and narrowly: the objective it ranks first loses
2.90 points against the best one, a random choice 2.99, and leaving ogbn-arxiv or Amazon Photo
out of the test set reverses the verdict. Effective rank points the wrong way: across objectives
on one backbone, a higher rank goes with a smaller gain.

### A seed does not pin a result down

The GCN and GIN models of Cora and CiteSeer were trained twice with the same seeds and
configuration, on a GPU server and on a laptop CPU. Both runs initialize models on CPU with
the same numerical seeds, but use different PyTorch versions; this comparison does not verify
initial-tensor equality. Augmentations also draw from the device's random generator. Thus
the comparison does not isolate a hardware effect. With a GCN a seed differs from its rerun by about half of what two
independent seeds differ by, with a GIN by about three quarters; the means over ten seeds and
the order of the objectives survive (τ 0.71 to 1.00). Compare means over seeds, never one seed
against the same seed on another machine.

### How much of the result is the method?

![Share of the variance explained by each factor, per dataset](https://raw.githubusercontent.com/Simocop7/graphssl/main/benchmarks/paper/figures/fig_shares.png)

On these graphs and with this protocol, the objective explains between a quarter and a half of
the variation of a reported accuracy, part of which depends on the backbone it is paired with,
and much less of what SSL adds over the encoder it started from. The shares describe this grid
of experiments; they are not causal estimates.

## What to report

1. Report the untrained encoder, the raw features and the propagated features (ÂᴷX, with K the
   depth of the encoder), scored in the same way, and the gain over the untrained encoder.
2. Evaluate the untrained encoder with normalization statistics computed on the graph (one forward
   pass), or say that it holds its initial ones.
3. Regularize the probe on validation data: choose the L2 penalty, and the feature normalization
   too, on the validation split. Standardizing removes the difference in scale between trained
   and untrained embeddings but understates sparse input features. Report the solver, the grid
   and whether the fit converged.
4. Select nothing on the test split, neither the pretraining epoch nor a probe setting.
5. Use more than one backbone, or say why one is enough, and report the ranking under each.
6. Use ten seeds or more, report intervals, and compare means over seeds, not seeds across
   machines.
7. Report the trajectory, or at least whether accuracy declines after its best validation step.
8. Do not choose an objective by effective rank.

## What this does not show

- One untuned configuration per objective in the main grid; the joint search (E11) tunes the GCN
  only, with 16 random configurations per objective.
- Node classification only, transductive, mostly on graphs where neighbors tend to share labels;
  three heterophily benchmarks (E10) and the year labels of ogbn-arxiv extend the comparison.
  Minesweeper has raw edge homophily 0.683 but adjusted homophily near zero because of class
  imbalance. E10 focuses on fixed-feature references and includes descriptive normalization checks.
- The probes of other codebases are re-implementations applied to GraphSSL's embeddings, not
  runs of those codebases' own pipelines.
- The device is fixed within a dataset and experiment but differs between datasets.
- The comparison with Â²X was made after the results of the six datasets were known; WikiCS and
  the three heterophilous graphs are its out-of-sample tests, E7 to E11 its checks with rules fixed
  in advance.
- Every main table evaluates the untrained encoder with its initial normalization statistics, as
  the analyses fixed in advance were defined; E7 gives the same numbers with statistics from the
  graph.

## Reproduce

Every number comes from the result files in `benchmarks/paper/`: one JSON per run with per-seed
metrics, the exact model configuration, the git commit and the package versions. Training is
driven by `benchmarks/paper_runs.sh` (Cora and CiteSeer) and `benchmarks/paper_v2.sh` (the other
datasets, ogbn-arxiv, E3, probes and metrics; see their headers) and `benchmarks/paper_e6.sh`
(E6: the input-feature rows, and training and scoring on WikiCS), `benchmarks/paper_e9.sh` (E9),
`benchmarks/paper_e10.sh` (E10), `benchmarks/e11_search.py` (E11), `benchmarks/e12_published.py`
with the official runners in `benchmarks/e12_official/` (E12; see `benchmarks/paper/e12/README.md`)
`compare_probes.py --random-splits 10` (E13) and `benchmarks/e14_measurement.py factorial`
and `scale` (E14, saved models only), and the analysis by:

```bash
P=benchmarks/paper
python benchmarks/analyze_factors.py $P/probes/*/probes__*.json --untrained-root $P/models_untrained --out $P/analysis
python benchmarks/analyze_representations.py --metrics $P/metrics/*/metrics__*.json \
  --probes $P/probes/*/probes__*.json --untrained-root $P/models_untrained --out $P/analysis
python benchmarks/analyze_e3.py           # E3: shared vs tuned, the decision rule
python benchmarks/analyze_trajectories.py # E4
python benchmarks/analyze_e5.py           # E5: training budget, the decision rule
python benchmarks/analyze_propagation.py  # E6: the propagated features, the test on WikiCS
python benchmarks/analyze_c10_edges.py e9   # E9, E10, E11: the rules fixed in advance
python benchmarks/analyze_c10_edges.py e10
python benchmarks/analyze_c10_edges.py e11
python benchmarks/analyze_e7_e8.py        # E7, E8 and the checks of the comparison with Â²X
python benchmarks/e12_published.py analyze # E12: published results and the official code
python benchmarks/analyze_e13.py          # E13: the random splits under the best-on-validation probe
python benchmarks/e14_measurement.py analyze # E14: probe preprocessing and embedding scale
python benchmarks/summarize_attribution.py   # the retrospective controls (selected method, replay, fixed family)
python benchmarks/paper_figures_v2.py     # the figures on this page
```

The summaries of E3, E4 and E5, with every per-objective number, are in
`benchmarks/paper/analysis/{e3,trajectories,e5}/summary.md`. Trained models are not committed.
