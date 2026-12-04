# One-dimensional PDE discovery benchmark

The runner compares character, BPE, Unigram LM, WordPiece, AST-BPE, prefix operators, and EqGPT GRE. It uses the existing pinned single-field, one-dimensional cohort and its HDF5 observations.

- **Paradigm 1** trains one trajectory-conditioned encoder–decoder per representation. It predicts a skeleton followed by ordered coefficient tokens in a single autoregressive sequence. The seven representations share the numeric vocabulary. Each coefficient uses a sign, four significant digits and a signed decimal exponent. The evaluator records decoded coefficients separately and fits and ranks candidates with the shared least-squares scorer. Use `--structure-only` for the earlier skeleton-only experiment.
- **Paradigm 3** pretrains the same autoregressive decoder architecture on a shared formula corpus. Each test trajectory starts from the pretrained state. The generator proposes candidates, the common numerical scorer ranks them, and the best available scored equations supervise the next round.

The direct model uses field, Fourier, and spatial-gradient features following [FoundPDE](https://arxiv.org/html/2610.26963v1). Its inference follows the generate-and-score design of [ODEFormer](https://arxiv.org/html/2310.05573). The iterative search follows the generate–evaluate–update loop of [EqGPT](https://www.nature.com/articles/s41467-025-65114-2). The shared scorer estimates derivatives with splines and fits linear coefficients by least squares. It ranks candidates by observed PDE residual on held-out grid points with a fixed complexity penalty. Rollout error is an additional diagnostic for periodic, first-order-in-time candidates with spatial derivatives up to order two. Independent-initial-condition rollouts and other boundary conditions need separate solver coverage.

## Run on the project server

Launch from the repo root and set the data and output paths to the project's data volume. The existing server environment provides the Python dependencies in the root `pyproject.toml` plus `h5py`.

```bash
project=/data1/users/liugang/src/eq-bpe/project
previous="$project/runs/trajectory_symbolic_1d_20261202"
split="$previous/research/trajectory_symbolic_1d/split.json"
cache="$previous/trajectory-cache"
output="$project/runs/benchmark_1d_20261204"

PYTHONPATH=src "$project/.venv/bin/python" -m benchmark_1d.run \
  --split "$split" --cache "$cache" --out "$output/cohort-audit" --audit-only

# Set CUDA_VISIBLE_DEVICES to a free device before launching.
PYTHONPATH=src "$project/.venv/bin/python" -m benchmark_1d.run \
  --split "$split" --cache "$cache" --out "$output/smoke" --device cuda \
  --smoke --steps 160 --width 32 --layers 1 --candidates 24
```

Each launch takes a new output directory. Omit `--smoke` to load the full existing cohort. `--paradigms 1` and `--paradigms 3` run one paradigm. `--backbone fno` switches the shared trajectory encoder in paradigm 1. The runner defaults to validation. Use the validation partition to choose one shared configuration per paradigm, then explicitly pass `--evaluation-split test` once the protocol is fixed. `--epochs` visits every training example the same number of times. `--steps` runs a fixed number of shared mini-batches. Both use linear warmup for the first 5% of updates and cosine decay to a tenth of the peak learning rate. Keep candidate count and the selection rule fixed across representations. Compare validation recovery and candidate hit rates when choosing a shared schedule. For a pilot, `--steps 21600 --validate-every-steps 360 --min-updates 2160 --patience 5` enables paradigm 1 early stopping and restores the lowest validation-loss checkpoint. With 23,040 trajectories and batch size 32, validation runs every half epoch and stopping can start after three epochs. Patience is counted in validation checks. Validation-only loss is a checkpoint signal. Compare validation structure recovery and candidate hit rates separately. The audit records actual updates. Use a fixed epoch count for equal-update comparisons. Token cross-entropy is a within-representation diagnostic. The default formula corpus starts with the unique training skeletons. `--formulas` optionally adds supported handbook skeletons after excluding the validation and test structures. Paradigm 3 then applies EqGPT-style SAT by default, using 32 equivalent sequences per source via the existing Study 3 sampler. The seven codecs see the same sequences in the same batch order. Learned vocabularies are fitted on the original corpus before permutation. The audit records counts of source formulas, total and distinct sequences, and a sequence hash. Use `--no-sat` for the unaugmented control.

## Comparability checks

1. `audit-data.json` records the dataset revision, disjoint expanded structure partitions, ordered observation IDs, formula corpus hash and codec round-trip coverage. `--audit-only` reads and checks every observation, and runs the shared fitter on a known skeleton for the first trajectory per system.
2. `audit-training.json` verifies identical initialization, tensor shapes and parameter counts within each paradigm. All four learned subword vocabularies use the same active capacity, including three control IDs. Plain BPE and AST-BPE share a byte alphabet and merge trainer, with AST legality enabled only for AST-BPE. The three fixed representations use their own native symbol counts. The decoder allocates the same tensor sizes to all seven representations and excludes inactive IDs from both loss and generation. All seven use the same example order, seed, batch size and update budget. The audit also reports actual target tokens, padded target positions, quadratic decoder self-attention position pairs, and training time. Equal example exposure is the primary comparison. A separate compute-matched experiment is needed for efficiency claims. The three fixed vocabularies differ in their active output sizes and symbol semantics, so the contrast between plain BPE and AST-BPE identifies the effect of AST merge constraints most directly. See [TokSuite](https://arxiv.org/abs/2512.20757) for a complementary tokenizer comparison design.
3. `audit-evaluation.json` verifies identical test order and proposal counts. Every proposal counts against the budget, including parse failures and duplicates. The scorer deduplicates candidate term groupings within a round. Paradigm 3 has the same feedback update cap for every representation. Actual updates and the examples used are logged because an empty eligible set produces no update. Feedback admits at most one candidate per expanded support and skips candidates whose re-encoded sequences exceed the context limit. For a comparison of feedback gains, run a shared `--no-feedback` arm with the same number of rounds and proposal count. The model-first recovery metric scores the highest model-ranked raw proposal in round one and counts a parse failure as a miss.

Each group saves a checkpoint and per-trajectory results with candidate budgets, parse and fit counts, recovery metrics, and rollout error when supported. A null rollout value indicates that the candidate is unsupported or the numerical solver did not complete within its budget.

Training uses causal scaled dot-product attention for right-padded batches. Generation caches self-attention keys and values and the projected trajectory memory, keeping the original parameter layout. The numeric suffix requires the expanded checkpoint vocabulary.

Use `prepare_expanded` and then `prepare_evaluation` with the release receipts to materialize the expanded HDF5 splits. The main split lists 23,040 training and 1,920 trajectories per evaluation fold.
