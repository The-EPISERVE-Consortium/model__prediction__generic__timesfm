# model__prediction__generic__timesfm

Zero-shot time-series forecasting with [Google TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch)
(200M-param foundation model) — no training or fine-tuning. Takes a parquet with
exactly two columns — x (first) and y (second) — and forecasts y with
10th/90th-percentile bounds.

**In:** `input.parquet` + `config.json` under `/work/input/`.
**Out:** `predictions.tsv` under `/work/output/`.

## Input

| Path | Description |
|---|---|
| `/work/input/input.parquet` | Exactly two columns: x (first) and y (second, the series to forecast). |
| `/work/input/config.json` | Run parameters — see [Config](#config). |

**x column**, by dtype:

- **datetime / numeric / timedelta** — unique, monotonic, evenly spaced; future x is extrapolated from that step.
- **ISO date strings** (`2025-10-31`, also with a time) — read as datetime, so the forecast gets dates as well.
- **other strings** (e.g. ISO weeks) — unique and monotonic, taken as-is (no sorting or date parsing). The output x column becomes integer positions and an `x_auto_converted` column is added: **1-indexed absolute row positions** in the input, so forecast step *i* is input row `end_of_history + i` and lines up with the source rows even with `prediction_offset` or a truncated history.

**y column** — the series to forecast. Interior NaN gaps of ≤ 8 rows are
interpolated; longer ones are rejected. Leading/trailing NaN runs are filled from
the nearest value. Needs ≥ `history_length + prediction_offset` rows.

## Output

`/work/output/predictions.tsv` — one row per forecast step (`<y>` is the y column's name):

| Column | Description |
|---|---|
| `<x_col>` | Extrapolated x value (synthetic integer position for string x). |
| `x_auto_converted` | 1-indexed absolute input-row position (string x only). |
| `<y>` / `<y>_q10` / `<y>_q90` | Point forecast / 10th / 90th percentile. |

## Config

Parameters are declared in [`model-card.json`](model-card.json), the model card (see
*Model card* below): `episerve:parameters` is a JSON Schema of `config.json` —
the source of truth for names, types, whether each is required, defaults and
bounds. `src/config_schema.py` reads it, and `src/run.py` checks `config.json`
against it at startup with `jsonschema`; an undeclared key is an error. Cross-field
rules it can't express (e.g. `history_length + prediction_offset` ≤ input rows,
listed as `rules` in the card) are checked once the data loads.

`prediction_offset` skips rows at the end before the history window — set it to
`prediction_length` to forecast over already-known data for back-testing.

**Validate a config without running the model:**

```bash
docker run --rm -v $(pwd)/work/input:/work/input <image> --check-config
```

Checks `config.json` against `model-card.json` and exits `0` (`config.json OK`) or `1`
(`ERROR:` lines); reads no data, loads no weights. Locally:
`WORK_DIR=./work python src/run.py --check-config`.

## Model card

[`model-card.json`](model-card.json) is the model card, following the EPISERVE
[model-card v1 spec](https://github.com/The-EPISERVE-Consortium/episerve_specs/blob/main/src/episerve_specs/specs/model_card/README.md):
parameters (`episerve:parameters`, a JSON Schema of `config.json`), input and
output files with their columns, resources and documentation. CI checks it
(job `model-card`); locally:

```bash
pip install "git+https://github.com/The-EPISERVE-Consortium/episerve_specs@v0.19.0"
episerve-validate model-card.json
```

The platform reads the card from this repository: the sync flow stores its
sections in the catalog, and the API checks a run's config against
`episerve:parameters` before starting it.

## Develop

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest tests/ -v          # TimesFM is mocked — no model download

docker build -t episerve/generic-timesfm:dev .
docker run --rm -v $(pwd)/work/input:/work/input -v $(pwd)/work/output:/work/output \
  episerve/generic-timesfm:dev
```

Model weights (~800 MB) download from Hugging Face on the first real run.
The weights are pinned to commit `1d952420fba87f3c6dee4f240de0f1a0fbc790e3` via
`_MODEL_REVISION` in `src/model.py`; update that constant deliberately when
upgrading the weights. They are not bundled in the container image.

## Release

Images built by CI include the source Git commit SHA in the OCI label
`org.opencontainers.image.revision`.

Push to `main` → CI builds, tests inside the image, and pushes `:latest` to GHCR.
`git tag v0.1.0 && git push origin v0.1.0` also publishes `:v0.1.0`.
