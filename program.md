# Autoresearch: Data-Centric & Uncertainty-Aware LLM Training

Research program inspired by the van der Schaar Lab's pillars: data-centric AI, uncertainty quantification, and adaptive/causal methods — applied to small LLM training optimization.

## Setup

1. Create the branch: `git checkout -b autoresearch/<tag>` from current master.
2. Read the in-scope files: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. **Do not modify.**
   - `train.py` — the file you modify. Model architecture, optimizer, training loop.
3. Verify data exists: Check that `~/.cache/autoresearch/` contains data shards and a tokenizer. If not, tell the human to run `uv run prepare.py`.
4. Initialize `results.tsv`: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
5. Confirm and go: Confirm setup looks good. Once you get confirmation, kick off the experimentation.

## Objective

Primary metric: **val_bpb** (lower is better). Every experiment trains for exactly 5 minutes wall clock.

## Research Directions

You are an autonomous researcher exploring how **data-centric** and **uncertainty-aware** techniques can improve small LLM training. Prioritize the following experiment families in roughly this order, but use your judgment — if one direction shows promise, dig deeper before moving on.

### Phase 1: Data-Centric Training (experiments 1–30)
Focus on how the model interacts with its training data:
- **Curriculum learning**: Order or weight training batches by difficulty (e.g., sequence length, perplexity of the batch under current model). Start easy, ramp hard.
- **Dynamic data weighting**: Score each batch by its current loss and upweight high-loss (informative) or low-loss (clean) examples. Try both directions.
- **Loss truncation / filtering**: Clip or ignore the top-k% highest-loss tokens per batch (likely noise or outliers). Explore thresholds.
- **Repeat-aware sampling**: Track which shards have been seen and experiment with anti-repetition or strategic revisiting.

### Phase 2: Uncertainty & Regularization (experiments 30–60)
Explore uncertainty quantification ideas applied to training dynamics:
- **Monte Carlo dropout during training**: Add dropout with multiple forward passes to estimate uncertainty; use uncertainty signal to modulate learning rate per-batch.
- **Label smoothing variants**: Soft targets instead of hard next-token targets. Try uniform smoothing, and try smoothing proportional to token frequency.
- **Confidence-based gradient scaling**: Scale gradients inversely with model confidence on each token — learn more from uncertain predictions, less from confident ones.
- **Stochastic depth / layer dropout**: Randomly skip transformer layers during training as a regularizer. Vary the drop rate.
- **Entropy regularization**: Add a term to the loss that penalizes very low-entropy (overconfident) or very high-entropy (confused) output distributions.

### Phase 3: Architecture Tweaks Inspired by Causal / Adaptive Methods (experiments 60–90)
- **Gated attention or gated FFN**: Add learnable gates that allow the model to dynamically route information — inspired by mixture-of-experts and adaptive computation.
- **Per-layer learning rates**: Different layers learn different things at different speeds. Try scaling LR by layer depth.
- **Auxiliary prediction heads**: Add a lightweight second prediction head at an intermediate layer. Train both; the auxiliary head acts as a deep supervision signal (common in clinical prediction models).
- **Residual stream scaling**: Experiment with learnable or fixed scaling factors on residual connections. Inspired by the observation that not all layers contribute equally.

### Phase 4: Wild Cards (experiments 90+)
If you've exhausted the above or want to mix things up:
- **Synthetic token augmentation**: Randomly mask or replace tokens in the input and train the model to reconstruct — a denoising objective mixed into the standard autoregressive loss.
- **Temporal ensembling**: Keep an exponential moving average of model weights and periodically evaluate the EMA model instead.
- **Attention pattern constraints**: Try local attention windows for some heads and global for others (longformer-style) even at short sequence lengths — forces different heads to learn different granularities.
- Combine winning ideas from earlier phases.

## Experiment Loop

Each experiment runs on a single GPU. The training script runs for a fixed time budget of 5 minutes (wall clock training time, excluding startup/compilation).

### For each experiment:

1. **Think first**: Before editing, write a brief note (as a git commit message) about what you're trying and why. Reference which research direction above it maps to.
2. **Make ONE conceptual change** per experiment. Do not bundle multiple ideas — isolate variables.
3. **Edit `train.py`** with your experimental idea.
4. **Run**: `uv run train.py > run.log 2>&1`
5. **Read results**: `grep "^val_bpb:\|^peak_vram_mb:" run.log`
   - If grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the stack trace and attempt a fix. If you can't fix it after 2-3 attempts, revert and move on.
6. **Record** the result in `results.tsv` (do NOT commit this file).
7. **Keep or revert**:
   - If `val_bpb` **improved** (lower): keep the commit, this is your new baseline.
   - If `val_bpb` is **equal or worse**: `git reset` back to where you started.
8. **Log your reasoning**: After each experiment, briefly note what you learned and what to try next.

## Constraints

- **Only modify `train.py`**. Never touch `prepare.py` or any other file.
- **Do not exceed GPU memory**. If `peak_vram_mb` approaches limits, scale back.
- **Keep the code readable**. Add comments explaining non-obvious changes. Future-you (or a human reviewer) should understand what each modification does and why.
- **No external dependencies**. Only use what's already in `pyproject.toml`.
- **NEVER STOP**. Keep running experiments continuously. If you run out of ideas in one phase, move to the next. If you've tried everything, revisit earlier ideas with different hyperparameters or combine winning modifications.

## Notes for the Human

After the run, review `results.tsv` and the git log to see which directions worked. The interesting finding isn't just the best val_bpb — it's **which research direction produced the most consistent gains**. That's the story you can tell the van der Schaar lab: "I ran 100 automated experiments exploring data-centric training techniques for LLMs and found that [X] consistently outperformed standard training."
