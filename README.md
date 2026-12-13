# Wunder Fund Alpha Connectome — Time-Series ML Research

[![Checks](https://github.com/harshilkgp/wunderfund-alpha-connectome/actions/workflows/checks.yml/badge.svg)](https://github.com/harshilkgp/wunderfund-alpha-connectome/actions/workflows/checks.yml)

Causal streaming prediction of two short-horizon financial targets from anonymized market features, with compact recurrent, convolutional and state-space components.

**Competition:** [Wunder Fund Alpha Connectome](https://wundernn.io/connectome/) · **Final public score:** **0.65574**, as confirmed by the participant. The metric is the mean of two global weighted Pearson correlations.

## Research focus

- Process 112 features sequentially while resetting state at sequence boundaries; update on warm-up rows without using future inputs.
- Build on the supplied GRU baseline with causal temporal/spectral encoders, normalized readouts and compact residual corrections.
- Explore training-only distillation, broader fitting coverage and shallow conditional corrections while keeping the deployed callback CPU-oriented.
- Compare candidates on sequence-based selection and audit sets, check streaming behavior, and record source/model hashes and validation provenance.

The local workspace contains 48 numbered candidate directories. These are saved experiments, not a verified count of leaderboard uploads. The final public score is an overall competition result and is **not attributed to `submission48`** without a matching leaderboard record. Its metadata records a local weighted Pearson of approximately 0.68167; local and public scores use different data and are not interchangeable.

## What this repository contains

| Path | Contents |
|---|---|
| `model/` | Selected `submission48` inference source; matching weights are not included |
| `archive/submission*/` | Saved Python candidate and helper sources |
| `archive/runs/` | Research, training, audit and export scripts |
| `docs/submission48/` | Selected saved design, attribution and audit records |
| `SOURCE_INVENTORY.json` | Candidate source hashes |
| `examples/streaming_demo.py` | Standalone synthetic causal-processing demonstration |
| `tests/test_demo.py` | Metric, reset and prefix-causality checks for that demonstration |

This is a **source archive and research case study**, not a packaged pretrained predictor. Competition data, model weights, caches and submission ZIPs are omitted. Archived scripts retain their original relative layout under `archive/` and historical dependencies; several expect artifacts from earlier experiments. Installing dependencies alone does not recreate the leaderboard model.

## Run the small demonstration

```bash
python -m pip install -r requirements-demo.txt
python examples/streaming_demo.py
python -m unittest discover -s tests -v
```

The demonstration uses synthetic data and illustrates sequential state updates and the scoring conventions. It is newly added educational code, not a reproduction of the competition model or its score.

## Study or reproduce the archived research

Obtain the official starter pack, data and API utilities through the [competition site](https://wundernn.io/connectome/) under its original terms. `requirements-research.txt` lists major research dependencies, not a locked recreation of every historical environment. Candidate inference also needs its matching saved weight files and the starter's `utils.py` on the Python path (`model/` holds the selected inference modules). Those artifacts are not included, so full end-to-end retraining and organizer inference are not claimed as verified here.

The competition data specification includes 20,000-row sequences and warm-up steps 0–98. State must update on every row. The score pools all selected rows globally for each target, clips both targets/predictions to [-2, 2], weights by absolute clipped target, and averages the two correlations; it does not average per-sequence scores.

## Results and limitations

The selected `submission48` records distinguish fitting, selection and audit samples and disclose inherited validation reuse. Its sequence-bootstrap comparison concerns a **local difference from an earlier candidate**, not uncertainty in the public leaderboard score. Historical validation exposure prevents calling this an independent untouched evaluation. Saved package-size and local streaming checks do not prove the organizer's Linux runtime limit was met; actual organizer-runtime measurement is not supplied.

## Attribution

The GRU baseline and API originate in the organizer starter pack. Candidate adaptations retain that provenance; the model was not developed entirely from scratch. See [saved attribution](docs/submission48/ATTRIBUTION.md) and the [research decision record](docs/submission48/RESEARCH.md) for mathematical and architectural references. Original competition materials and data retain their own terms. The supplied competition timeline lists final submissions on November 15, 2026 and winner announcement on December 1, 2026; this portfolio was prepared after those dates.
