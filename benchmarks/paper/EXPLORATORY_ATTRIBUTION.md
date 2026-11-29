# Exploratory analyses of the interpretation of pretraining gains

This extension was designed on 29 November 2026, after observing E1–E11. It is
retrospective, not an external preregistration or a modification of the original
decision rules. Results go into separate files under `analysis/attribution/`.

## Selecting a deployable objective from the existing E11 search

For each graph, retain each objective's configuration selected by the original
three search seeds (100–102). Select one objective by the largest corresponding
stage-two mean validation accuracy; break exact ties lexicographically by objective
name. Never inspect final-seed validation or test accuracy to make this choice.
Evaluate the chosen objective on final seeds 0–4, selecting each final probe by
validation exactly as in E11. Report the average over all objectives separately,
and label the largest test mean as a descriptive oracle. Bootstrap final seed
indices with 10,000 draws, RNG seed 20261129; the fixed-feature score is conditional
on the existing split and validation-selected probe. The interval does not repeat
the search or quantify uncertainty across graphs or splits.

## Scale control on existing Coauthor CS GCN checkpoints

Use encoder seeds 0–2, all eight shared-recipe objectives and their saved untrained
GCNs. This small diagnostic is not a replication of the full ten-seed aggregate.
Extract all representations on CPU with three Torch threads and stored statistics.
Keep labels, classifier initialization and optimizer identical across interventions:
100 full-batch Adam steps, lr 0.01, no weight decay, Xavier weights, zero bias,
probe seeds 0–4. Compare positive scalar multipliers 0.1, 1 and 10, plus a
label-free norm-matching rule: for each encoder seed, rescale every representation
to the mean node norm averaged over its eight pretrained representations. There is
no choice among scales based on validation or test accuracy.

Record multipliers, mean node norms, coordinate standard deviations, classifier
training loss, validation/test scores and training gains. Repeat the short probe
with training-node coordinate standardization as an invariance control. Use the
default standardized regularized probe at the original scale and norm-matched
scale. Compare the same three encoder seeds against archived graph-calibration
results, making any device/probe-repeat mismatch explicit. Do not attribute all
BatchNorm effects to global scale: calibration changes intermediate activations
and can change embedding geometry.

## Feasibility gates for other suggestions

Recover a tuned untrained reference only if the actual initial encoder state can
be certified; same numerical seeds alone do not certify it across software
versions. If saved initial states or a faithful replay cannot establish matching,
report the limitation instead of relabeling fresh random encoders as matched.
Inspect existing alternative-split and fixed-feature records before scheduling
any inference. Preserve the original two-step reference and all thresholds. Cost
comparisons require the same hardware and timing boundaries; no unmatched speedup
will be reported.
