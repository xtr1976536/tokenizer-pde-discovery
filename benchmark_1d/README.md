# One-dimensional PDE discovery benchmark

The runner compares character, BPE, Unigram LM, WordPiece, Hard AST-BPE, prefix operators, and EqGPT GRE. It uses the existing pinned single-field, one-dimensional cohort and its HDF5 observations.

- **Paradigm 1** trains one trajectory-conditioned encoder–decoder per representation. It generates a fixed number of equation candidates, then fits and ranks them on the observation.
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

Each launch takes a new output directory. Omit `--smoke` to load the full existing cohort. `--paradigms 1` and `--paradigms 3` run one paradigm. `--backbone fno` switches the shared trajectory encoder in paradigm 1. The main run uses a fixed optimizer step budget. The validation partition is audited for coverage and leakage and is available for a later validation-based experiment protocol. The default formula corpus contains the unique training skeletons. `--formulas` optionally adds supported handbook skeletons after excluding the validation and test structures.

## Comparability checks

1. `audit-data.json` records the dataset revision, disjoint expanded structure partitions, ordered observation IDs, formula corpus hash and codec round-trip coverage. `--audit-only` reads and checks every observation, and runs the shared fitter on a known skeleton for the first trajectory per system.
2. `audit-training.json` verifies identical initialization, tensor shapes and parameter counts within each paradigm. All four learned subword vocabularies use the same active capacity, including three control IDs. Plain BPE and Hard AST-BPE share a byte alphabet and merge trainer, with AST legality enabled only for Hard AST-BPE. The three fixed representations use their own native symbol counts. The decoder allocates the same tensor sizes to all seven representations and excludes inactive IDs from both loss and generation. All seven use the same example order, seed, batch size and update budget.
3. `audit-evaluation.json` verifies identical test order and proposal counts. Every proposal counts against the budget, including parse failures and duplicates. The scorer deduplicates candidate term groupings within a round. Paradigm 3 has the same feedback update cap for every representation. Actual updates are logged because an empty eligible set produces no update.

Each group saves a checkpoint and per-trajectory results with candidate budgets, parse and fit counts, recovery metrics, and rollout error when supported. A null rollout value indicates that the candidate is unsupported or the numerical solver did not complete within its budget.
