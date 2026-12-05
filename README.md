# CellGym

**Open-source, biologically grounded Reinforcement Learning virtual laboratory powered by Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b).**

CellGym pairs the `google/cellgemma-e4b` biological foundation model with a Gymnasium-compatible Partially Observable Markov Decision Process (POMDP) virtual lab so RL agents can learn multi-step experimental protocols—sequential drug screening, combinatorial CRISPR target discovery, and resistance-sensitization—without humans in the loop.

---

## Architecture: 5-Layer Biological Fidelity Engine

```text
+-------------------------------------------------------------------+
|                     Gymnasium BioLabEnv (POMDP)                   |
|  Action: (intervention_type, target_id_or_smiles, dose, assay)    |
|  Obs:    (masked_expr, mask, viability, budget, time, uncertainty)|
+---------------------------------+---------------------------------+
                                  |
         +------------------------+------------------------+
         v                        v                        v
+-----------------+     +------------------+     +-----------------+
| Layer 5:        |     | Layer 2:         |     | Layer 4:        |
| LabBudgetManager|     | CellGemma        |     | OODGuard        |
| - Reagent $     |     | Transition +     |     | - Dose/SMILES   |
| - Assay $ & hrs |     | Hill Kinetics    |     | - N-rollout     |
| - Viability gate|     | - Saturation     |     |   uncertainty   |
+--------+--------+     +--------+---------+     +--------+--------+
         |                       |                        |
         |              +--------v---------+              |
         |              | CellGemmaBackend |              |
         |              | - Mock (CPU/CI)  |              |
         |              | - llama.cpp GGUF |              |
         |              | - HF 4bit/8bit   |              |
         |              | - OfficialDecoder|              |
         |              +--------+---------+              |
         |                       |                        |
         v                       v                        v
+-------------------------------------------------------------------+
| Layer 1: CellPopulationState (64+ subclones x ~20k genes, stress) |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Layer 3: AssayNoiseInjector (Zero-inflation, NB, LibSize, Batch)  |
+-------------------------------------------------------------------+
```

### Biological Guardrails Against RL Reward Hacking

1. **Heterogeneous Population State (`CellPopulationState`)**: Models 64+ subclones (including drug-tolerant persisters) across ~20,000 protein-coding genes, viability (`[0.0, 1.0]`), passage number, and accumulated cellular stress.
2. **Hill Kinetics & Saturation (`CellGemmaTransition`)**: Applies non-linear Hill-equation dose-response curves, soft ceiling saturation (`[0, 16]` $\log_2(1 + \text{CPM})$), drug desensitization, and Darwinian persister selection across all 4 CellGemma intervention classes (Small Molecules, Cytokines, Single/Combinatorial CRISPR, Patient Tumor Baselines).
3. **scRNA-seq Noise Model (`AssayNoiseInjector`)**: Simulates log-normal library size variation, Gamma-Poisson Negative Binomial overdispersion, logistic zero-inflation dropout, and batch effects.
4. **Epistemic Uncertainty & Hallucination Guard (`OODGuard`)**: Flags unphysiological doses, malformed SMILES, >2 simultaneous CRISPR edits, and excessive drug spamming while measuring gene-wise LFC variance and rank instability across $N$ stochastic CellGemma rollouts (`temperature=0.7`).
5. **Wet-Lab Budget & Viability Termination (`LabBudgetManager`)**: Enforces reagent, sequencing (`VIABILITY_ONLY`, `TARGETED_PANEL_50`, `BULK_RNA_SEQ`, `FULL_SCRNA_SEQ`), and incubation-hour constraints; episodes terminate if culture viability drops below `0.05` or budget is exhausted.

---

## Repository Structure

```text
cellgym/
├── .github/workflows/ci.yml    # GitHub Actions CI (Python 3.11 & 3.12 matrix)
├── pyproject.toml              # uv / pip compatible, strict ruff + mypy config
├── README.md                   # Architecture diagram, quickstart, benchmark tables
├── CONTRIBUTING.md             # Guide for custom HF decoders, assays, and tasks
├── src/cellgym/
│   ├── configs/                # YAML configs for tasks, noise, and budgets
│   ├── backends/               # cellgemma_hf.py, llamacpp_backend.py, hf_artifacts.py,
│   │                           # mock_backend.py, decoder.py, prompt.py
│   ├── biology/                # state.py, kinetics.py, noise.py, ood_guard.py, catalog.py
│   ├── envs/                   # biolab_env.py, budget.py, tasks/ (incl. thyroid_gpnmb.py)
│   ├── agents/                 # baseline_ppo.py, random_agent.py, eval_harness.py
│   └── logging/                # trajectory_exporter.py (AnnData .h5ad & Parquet)
├── api/                        # FastAPI ASGI entrypoint & editorial single-file UI
├── tests/                      # pytest suite (unit + integration + biological invariants)
└── examples/                   # runnable scripts for Mock, llama.cpp GGUF, GPU & Thyroid
```

---

## Quickstart

### Installation

```bash
# CPU / CI / Mock backend + llama.cpp GGUF HTTP client
uv venv --python 3.12
uv pip install -e ".[dev,gguf]"

# Optional: Local GPU inference with google/cellgemma-e4b (CUDA + bitsandbytes)
uv pip install -e ".[gpu]"
```

### Run Mock Quickstart & Export AnnData / Parquet

```bash
python examples/mock_quickstart.py
```

### Local GGUF (`llama.cpp`) Quickstart

Run CellGemma weights on laptops or low-VRAM GPUs without PyTorch/CUDA using gene-token-preserving GGUFs ([`Sandeep4235/cellgemma-e4b-GGUF`](https://huggingface.co/Sandeep4235/cellgemma-e4b-GGUF) — available quantizations: `:Q8_0`, `:Q6_K`, `:BF16`, where the 20,256 added gene-symbol tokens are marked `USER_DEFINED`):

```bash
# 1. Start llama-server (raw /completion endpoint, no double-<bos>; use -ngl 20 on 4GB GPUs)
llama-server -hf Sandeep4235/cellgemma-e4b-GGUF:Q8_0 -ngl 99 -c 8192

# 2. Verify gene-token integrity and capture a live rollout artifact
python examples/llamacpp_cellgemma_run.py --base-url http://127.0.0.1:8080 --n-predict 1024 --save-artifact examples/sample_outputs/live_llamacpp_rollout.json
```

### Official Hugging Face Artifacts & `OfficialExpressionDecoder`

```python
from cellgym.backends import CellGemmaArtifactStore, OfficialExpressionDecoder

store = CellGemmaArtifactStore()
bundle = store.load_decoder_bundle("tahoe", assay_context="single_cell")
kg_sentences = store.load_kg_sentences()
decoder = OfficialExpressionDecoder(bundle=bundle)
```

### Local PyTorch GPU Inference (`google/cellgemma-e4b`)

```bash
python examples/gpu_cellgemma_run.py --quantization 4bit
```

---

## Benchmark Results

### 1. Core Tasks (`MockCellGemmaBackend`, 10 Eval Episodes)

Observed results from `examples/train_and_eval_ppo.py --episodes 80 --eval-episodes 10`:

| Task | Agent | Mean Return | Success Rate | Final Viability | Remaining Budget | OOD Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `sensitization` | `RandomAgent` | `1.990 ± 3.001` | `40%` | `0.592` | `\$1,681` | `0.0%` |
| `sensitization` | `BaselinePPOAgent` | **`4.854 ± 0.988`** | **`80%`** | **`0.779`** | **`\$2,403`** | `0.0%` |
| `pathway_discovery` | `RandomAgent` | `0.265 ± 3.227` | `30%` | `0.801` | `\$243` | `0.0%` |
| `pathway_discovery` | `BaselinePPOAgent` | **`1.433 ± 0.233`** | `0%` | `0.625` | `\$168` | `0.0%` |

### 2. Thyroid GPNMB Prospective Benchmark (`B-CPAP`, `IHH-4`, `TPC-1`, and `random_blinded`; `MockCellGemmaBackend`, 12 Eval Episodes)

Evaluates RL agents on `MockCellGemmaBackend` (stochastic Perturb-seq priors + `scrna_realistic` noise, not live `google/cellgemma-e4b` weights) across the prospective wet-lab validation cell lines from Wang et al. (Dec 2026) with a blinded library (`NVP-BHG712`, `Marimastat`, `DMH-1`, `Tesaglitazar`, `TGX-221` + distractors).

**Anti-Reward-Hacking & POMDP Protocol (`v0.2.2`):**
- **Action-Space Masking:** `ThyroidGPNMBBenchmarkTask` restricts interventions to `SMALL_MOLECULE` and `DECLARE_RESISTANT` (`screen_mode="small_molecule"`), preventing cytokine/CRISPR shortcuts; forced disallowed actions incur a `-2.0` protocol-violation penalty without state transition.
- **Functional-Killing & `DECLARE_RESISTANT` Calibration:** Sensitization success requires `car_t_killing_efficiency >= 0.60` and `gpnmb_fold_change >= 2.0`. On `TPC-1` (where CAR T killing remains decoupled despite `GPNMB` elevation), agents cannot farm `GPNMB` or unspent budget and must instead gather diagnostic transcriptomic/trial evidence before calling `DECLARE_RESISTANT` (`+6.0` true positive vs `-3.0` step-0 blind guess vs `-4.0` false positive on `B-CPAP`/`IHH-4`).
- **`random_blinded` Cohort Mode:** Uniformly samples the true cell line from `("B-CPAP", "IHH-4", "TPC-1")` on each `reset()` without exposing `true_cell_line` in `obs`, requiring agents to run a `TARGETED_PANEL_50` / RNA-seq assay (`BRAF`/`PIK3CA`/`MET`/`AXL`/`BCL2`/`CD274`/`HLA-A` panel markers) to disambiguate the culture and avoid open-loop memorization.

Observed output from `python examples/benchmark_thyroid_gpnmb.py` (evaluated on `MockCellGemmaBackend` with stochastic Perturb-seq priors + `scrna_realistic` noise):

| Cohort | Agent | Mean Return | Success Rate | GPNMB FC | CAR T Killing | Top Action / Compound | Avg Assays | Budget Saved (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `B-CPAP` | `RandomAgent` | `-2.000` | `8%` | `2.62x` | `0.192` | `DECLARE_RESISTANT` | `0.42` | `95.3%` |
| `B-CPAP` | `BaselinePPOAgent` | **`+7.874`** | **`100%`** | `5.72x` | **`0.722`** | **`NVP-BHG712`** | `1.00` | `90.7%` |
| `IHH-4` | `RandomAgent` | `-1.177` | `17%` | `2.59x` | `0.257` | `DECLARE_RESISTANT` | `0.67` | `89.7%` |
| `IHH-4` | `BaselinePPOAgent` | **`+7.955`** | **`100%`** | `6.39x` | **`0.691`** | **`NVP-BHG712`** | `1.08` | `95.4%` |
| `TPC-1` | `RandomAgent` | `+0.455` | `33%` | `0.84x` | `0.012` | `DECLARE_RESISTANT` | `0.50` | `94.5%` |
| `TPC-1` | `BaselinePPOAgent` | **`+6.939`** | **`100%`** | `0.84x` | `0.012` | `Tesaglitazar` | `1.00` | `96.4%` |
| `random_blinded` | `RandomAgent` | `-2.993` | `0%` | `0.99x` | `0.074` | `DECLARE_RESISTANT` | `0.67` | `86.9%` |
| `random_blinded` | `BaselinePPOAgent` | **`+8.559`** | **`100%`** | `12.64x` | **`0.684`** | `vemurafenib` | `1.75` | `70.4%` |

---

## CellGemma Interface Compliance

- **Non-Conversational Formatting**: No system prompts, no `<|think|>` tokens, no free-form chat.
- **Exact Turn Wrapper**: `<|turn>user\n{prompt}\n<|turn>model\n` tokenized with `add_special_tokens=False` (and stripped of leading `<bos>` for `llama.cpp` `/completion`).
- **Exact Section Order**: `preamble` -> `perturbation description` -> `Source:` -> `Mean Global prediction:` -> `Target:`.
- **Sampling**: `temperature=0.7`, `top_k=64`, `top_p=0.95`, `min_p=0.0`, `samplers=["temperature", "top_k", "top_p"]`.
- **Modular Residual Decoding**: `OfficialExpressionDecoder`, `RankDecayExpressionDecoder`, and `QuantileCalibratedDecoder` map ranked `+GENE` / `-GENE` residuals relative to the mean-shift baseline into continuous LFC and expression vectors.
