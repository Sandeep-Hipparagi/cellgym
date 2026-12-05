# Contributing to CellGym

Thank you for contributing to **CellGym**! All contributions must preserve biological fidelity, strict CellGemma inference formatting, and full CI compatibility without requiring GPU weights.

## Development Setup

```bash
uv venv --python 3.12
uv pip install -e ".[dev,gguf]"
pytest -v
ruff check src tests examples
mypy src
```

## 1. Plugging in Custom `ExpressionDecoder` Weights from Hugging Face

CellGym supports loading dataset-specific CellGemma decoder bundles directly from Hugging Face Hub or a local directory via `CellGemmaArtifactStore` and `OfficialExpressionDecoder`:

1. **Bundle layout** under `decoders/<dataset_name>/` in your HF repository (or local `cache_dir`):
   - `config.json`: metadata including `assay_type` (e.g., `"single_cell"` or `"bulk_l1000"`), `residual_scale`, `rank_decay`, and `max_abs_residual`.
   - `mean_delta_global.json`: mapping of uppercase HGNC gene symbols to mean global shift deltas (or `{"genes": [...], "deltas": [...]}`).
   - `model.safetensors`: projection or scaling tensors (`gene_scale`, `decoder.weight`/`decoder.bias`, etc.).
2. **Loading & validation**:
   ```python
   from cellgym.backends import CellGemmaArtifactStore, OfficialExpressionDecoder

   store = CellGemmaArtifactStore(repo_id="your-org/your-cellgemma-decoders")
   bundle = store.load_decoder_bundle("your_dataset", assay_context="single_cell")
   decoder = OfficialExpressionDecoder(bundle=bundle)
   ```
   `CellGemmaArtifactStore.validate_assay_compatibility` automatically warns if a single-cell decoder is paired with a bulk assay context (or vice versa).
3. **Custom Python Decoders**: Subclass `ExpressionDecoder` in `src/cellgym/backends/decoder.py`, decorate with `@DecoderRegistry.register("your_decoder_name")`, ensure `decode(...)` tracks `unmapped_genes` and bounds expression to `[0.0, max_expression]`, and add unit tests using synthetic `.safetensors` fixtures.

## 2. Adding a New Assay Readout

1. Add the assay enum member to `AssayReadoutType` in `src/cellgym/biology/noise.py`.
2. Add cost (`assay_costs_usd`) and duration (`assay_durations_hours`) defaults in `src/cellgym/configs/budgets/*.yaml` and `src/cellgym/config.py`.
3. Implement measurement noise/masking behavior in `AssayNoiseInjector.measure(...)`, keeping partial observability intact (`observed_mask = 0.0` for unmeasured genes).

## 3. Adding a New Benchmark Task (`RewardRegistry`)

1. Subclass `BaseTask` in `src/cellgym/envs/tasks/your_task.py`.
2. Decorate with `@RewardRegistry.register("your_task")`.
3. Provide a corresponding YAML configuration in `src/cellgym/configs/tasks/your_task.yaml`.
4. Include anti-reward-hacking penalties (viability preservation, off-target drift, OOD penalty, and resource efficiency) inside `compute_step_reward(...)`.
5. Add biological invariant tests in `tests/` confirming that unphysiological actions or lethal toxicity cannot yield high positive returns.

## Code Quality Gates

- **Type checking**: `mypy src` (strict mode enabled).
- **Linting**: `ruff check src tests examples`.
- **Testing**: `pytest -v` (all unit, integration, and biological invariant tests must pass in CPU mock mode).
