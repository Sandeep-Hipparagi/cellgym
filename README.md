# CellGym

**Open-source, biologically grounded Reinforcement Learning virtual laboratory powered by Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b).**

CellGym pairs the `google/cellgemma-e4b` biological foundation model with a Gymnasium-compatible Partially Observable Markov Decision Process (POMDP) virtual lab so RL agents can learn multi-step experimental protocols—sequential drug screening, combinatorial CRISPR target discovery, and resistance-sensitization—without humans in the loop.

**[Technical Monograph](https://sandeep-hipparagi.github.io/cellgym/)** · **[Live RL Virtual Lab (Vercel)](https://cellgym-gamma.vercel.app)** · **[Live CellGemma E4B Studio (HF Space)](https://huggingface.co/spaces/Sandeep4235/cellgemma)** · **[GGUF Weights (`Sandeep4235/cellgemma-e4b-GGUF`)](https://huggingface.co/Sandeep4235/cellgemma-e4b-GGUF)**

## Product Walkthrough & Architecture Demo

https://github.com/Sandeep-Hipparagi/cellgym/releases/download/media-v2/brag.mp4

[![cellgym demo](docs/assets/media/preview.webp)](https://github.com/Sandeep-Hipparagi/cellgym/releases/tag/media-v2)

<!-- Note: Use https://raw.githubusercontent.com/Sandeep-Hipparagi/cellgym/main/docs/assets/... if publishing long_description to PyPI. -->
<p align="center">
  <img src="docs/assets/rl-virtual-lab-bcpap.png" alt="CellGym RL Virtual Lab showing a B-CPAP Marimastat 3-step trajectory reaching 5.86x GPNMB fold-change and 0.729 CAR-T killing" width="100%" />
  <br />
  <em>CellGym RL Virtual Lab (<code>thyroid_gpnmb</code>): <code>B-CPAP</code> rollout achieving <code>5.86x</code> GPNMB fold-change and <code>0.729</code> CAR T killing (<code>SOLVED</code> in 3 steps).</em>
</p>

---

## Architecture: 5-Layer Biological Fidelity Engine

```mermaid
flowchart TB
    subgraph CLIENT["User and Client Layer"]
        UI["Browser UI<br/>api/templates/index.html<br/>RL Virtual Lab + Lazy-Mounted HF ZeroGPU Studio"]
        CLI["CLI and Training Scripts<br/>examples/*.py"]
    end

    subgraph APIRL["API and RL Policy Layer"]
        API["FastAPI<br/>api/index.py<br/>/api/health and /api/simulate"]
        W["Pre-trained v4 Weights<br/>api/weights/*.npz"]
        PPO["BaselinePPOAgent<br/>Decoupled Actor-Critic<br/>POMDP belief memory + action-conditioned target masking"]
    end

    subgraph ENV["5-Layer Biological POMDP — BioLabEnv"]
        ENV_L5["L5: LabBudgetManager<br/>USD, hours, viability gate"]
        ENV_L4["L4: OODGuard<br/>SMILES/dose checks + N-rollout uncertainty"]
        ENV_L2["L2: CellGemmaTransition<br/>Hill kinetics and saturation"]
        ENV_L1["L1: CellPopulationState<br/>64 subclones × 20k genes"]
        ENV_L3["L3: AssayNoiseInjector<br/>NB + dropout + 50-gene mask"]
    end

    subgraph BACKENDS["Inference Backends — CellGemmaBackend"]
        BK_MOCK["MockCellGemmaBackend<br/>CPU/CI"]
        BK_GGUF["LlamaCppCellGemmaBackend<br/>Sandeep4235/cellgemma-e4b-GGUF"]
        BK_HF["HuggingFaceCellGemmaBackend<br/>google/cellgemma-e4b bfloat16"]
        DEC["ExpressionDecoder<br/>Official / RankDecay / QuantileCalibrated"]
    end

    subgraph EXPORT["Export and Artifacts"]
        EXP["TrajectoryExporter<br/>.parquet / .h5ad"]
    end

    UI -->|"POST /api/simulate"| API
    API --> PPO
    W -->|"v4 npz checkpoint"| PPO
    CLI -->|"gym API"| PPO
    PPO -->|"action"| ENV_L5
    ENV_L5 -->|"viability / budget gate"| ENV_L4
    ENV_L4 -->|"validated intervention"| ENV_L2
    ENV_L2 -->|"latent state update"| ENV_L1
    ENV_L1 -->|"true expression"| ENV_L3
    ENV_L3 -->|"masked obs + reward"| PPO
    ENV_L2 -->|"perturbation query"| BK_MOCK
    ENV_L2 --> BK_GGUF
    ENV_L2 --> BK_HF
    BK_MOCK -->|"stochastic Perturb-seq priors"| ENV_L2
    BK_GGUF -->|"ranked residuals"| DEC
    BK_HF --> DEC
    DEC -->|"decoded expression / LFC"| ENV_L2
    PPO -->|"rollout trajectories"| EXP

    classDef client fill:#F8FAFC,stroke:#94A3B8,color:#0A0A0A
    classDef policy fill:#1E293B,stroke:#FF5500,color:#FAFAFA,stroke-width:2px
    classDef layer fill:#334155,stroke:#64748B,color:#FAFAFA
    classDef backend fill:#F1F5F9,stroke:#94A3B8,color:#0A0A0A
    classDef artifact fill:#F8FAFC,stroke:#94A3B8,color:#0A0A0A
    class UI,CLI client
    class API,W,PPO policy
    class ENV_L1,ENV_L2,ENV_L3,ENV_L4,ENV_L5 layer
    class BK_MOCK,BK_GGUF,BK_HF,DEC backend
    class EXP artifact
    style CLIENT fill:#F8FAFC,stroke:#CBD5E1,color:#0A0A0A
    style APIRL fill:#1E293B,stroke:#FF5500,color:#FAFAFA
    style ENV fill:#0F172A,stroke:#FF5500,color:#FAFAFA
    style BACKENDS fill:#F8FAFC,stroke:#CBD5E1,color:#0A0A0A
    style EXPORT fill:#F8FAFC,stroke:#CBD5E1,color:#0A0A0A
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
├── requirements.txt            # Pinned install fallback
├── vercel.json / .vercelignore # Vercel deployment config & bundle exclusions
├── LICENSE                     # Apache-2.0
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
├── api/                        # FastAPI ASGI entrypoint, editorial UI & pre-trained PPO weights
│   ├── index.py                # /api/health & /api/simulate serverless endpoints
│   ├── templates/index.html    # Two-tab RL Virtual Lab + Live CellGemma Studio UI
│   └── weights/                # Pre-trained thyroid_gpnmb PPO .npz checkpoints
├── docs/
│   └── assets/                 # README UI screenshots (excluded from wheel & Vercel bundle)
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

## Interactive Web Lab & Live Studio

The [CellGym Vercel deployment](https://cellgym-gamma.vercel.app) exposes a two-tab editorial interface backed by FastAPI (`api/index.py`) and pre-trained `thyroid_gpnmb` PPO checkpoints:

1. **RL Virtual Lab (`#panelLab`)**: Run `BaselinePPOAgent`, `RandomAgent`, or manual protocols across `random_blinded`, `B-CPAP`, `IHH-4`, and `TPC-1` cohorts, inspect step-by-step assay traces, and review local [`Sandeep4235/cellgemma-e4b-GGUF`](https://huggingface.co/Sandeep4235/cellgemma-e4b-GGUF) runtime and quantization benchmarks (`Q8_0`, `Q6_K`, `BF16` with `20,256` preserved `USER_DEFINED` gene tokens and `253/253` Hugging Face tokenizer parity).
2. **Live CellGemma Studio (`#panelStudio`)**: Lazy-mounts the live [`google/cellgemma-e4b` Hugging Face ZeroGPU Space](https://huggingface.co/spaces/Sandeep4235/cellgemma) to run single-cell small-molecule and CRISPRi perturbations end to end.

<p align="center">
  <img src="docs/assets/cellgemma-studio-panobinostat.png" alt="Live CellGemma E4B Studio showing A549 Cell #0 treated with Panobinostat 0.50 uM, radial expression shift plot, and Top 45 UP and 45 DOWN genes" width="100%" />
  <br />
  <em>Live CellGemma E4B Studio (<code>A549 Cell #0</code> + <code>Panobinostat 0.50 µM</code>): Stage 1 residual generation + Stage 2 ExpressionDecoder radial shift plot and Top 45 UP / 45 DOWN genes.</em>
</p>

<p align="center">
  <img src="docs/assets/cellgemma-studio-crispr-tp53.png" alt="CellGemma Studio CRISPR Knockdown mode on K562 targeting TP53 with 95 STRING interaction links and deterministic sampling controls" width="560" />
  <br />
  <em>CRISPRi knockdown mode (<code>K562</code>) with STRING functional interaction context (<code>TP53</code>, 95 STRING links) and deterministic sampling controls.</em>
</p>

---

## Benchmark Results

> **Surrogate backend disclaimer:** Every metric below was produced by `MockCellGemmaBackend` (stochastic Perturb-seq priors + `scrna_realistic` noise) on CPU/CI — **not** by live `google/cellgemma-e4b` GPU inference. Surrogate numbers measure relative RL policy quality and must never be conflated with live model rollouts.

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
