# Does reward-based filtering change solution coverage?

For Countdown prompts with multiple correct expression trees, how does rollout allocation affect the fraction of those trees recovered after training? A policy can improve pass@1 by concentrating probability on a single successful expression. Measuring coverage alongside pass@k distinguishes that outcome from a broader increase in solution diversity.

## Measurement

Enumerate valid expression trees using the supplied numbers exactly once. Canonicalize commutative operands. Associative rearrangements can still count as separate trees, so coverage measures syntactic diversity. For each prompt, divide the number of distinct correct trees sampled by the number enumerated. Compare checkpoints on the same held-out prompts at the same sampling depth.

## Allocation

- Uniform sampling draws a fixed group per prompt.
- Filtering retains groups with both successful and unsuccessful attempts. Charge discarded responses to the same budget. With a fixed loss denominator and identical draws, removing zero-advantage groups leaves the gradient unchanged.
- The pilot policy probes multiple prompts and allocates the remaining draws to one prompt, preferring a mixed pilot. This changes the sampling distribution.

## Controls and scope

Start with a frozen-policy probe on development prompts. Sweep group sizes 2, 4 and 8 at 16 generated responses per update across three seeds. Record generated tokens separately because response lengths vary. Evaluate 3-number prompts and 4-number distribution shifts separately. Hold out test prompts while choosing hyperparameters.

The training loop takes a single on-policy step per batch. Its group-normalized objective omits clipping and KL penalties. The comparison arms isolate loss normalization, group filtering and pilot selection. They do not reproduce full training recipes.

## Pending validation

GPU training, matched token budgets, seed-level uncertainty estimates and coverage at a matched number of correct samples remain open. The repository contains no model performance claims.
