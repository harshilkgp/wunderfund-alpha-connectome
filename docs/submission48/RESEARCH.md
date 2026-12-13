# Research and decision record

The requested deliverable is one selected ZIP. Internal experiments stay as code,
weights and reports; they are not additional upload candidates.

Reviewed 28 October 2026:

- Zhang, Zohren and Roberts, [DeepLOB](https://arxiv.org/abs/1808.03668).
  Convolutional and recurrent models combine cross-feature structure with history.
  The existing competitive model already has a causal CNN and GRU. The anonymized
  feature index is not a depth ordering, so the paper's spatial convolution layout
  cannot be copied literally.
- Kolm, Turiel and Westray, [Deep Order Flow Imbalance](https://doi.org/10.2139/ssrn.3900141).
  Stationary order-flow inputs motivate retaining the existing causal EMA
  deviations and volatility normalization. The supplied features are transformed;
  constructing textbook raw-price order flow without checking semantics is not justified.
- Xu, Gould and Howison, [Multi-Level Order-Flow Imbalance](https://arxiv.org/abs/1907.06230).
  Information beyond the top of the book supports retaining all supplied book
  components. Its contemporaneous explanatory result does not establish future
  forecasting improvement for this competition.
- Hinton, Vinyals and Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531).
  A large training-only network can teach a smaller model. Applying regression
  distillation here is an experimental adaptation; any benefit must be measured.
- Wortsman et al., [Model soups](https://arxiv.org/abs/2203.05482).
  Weight interpolation offers a way to control fine-tuning changes without
  extra deployment cost. Results on other tasks do not establish benefit here.
- Berti and Kasneci, [TLOB](https://arxiv.org/abs/2502.15757), 2025.
  The authors also report a strong MLP baseline alongside their dual-attention
  model. This motivates retaining a compact nonlinear control; their trend
  classification benchmarks do not establish performance on this weighted
  regression task or within its callback time limit.
- Mohl et al., [Understanding the Inner Workings of a State-Space Foundation
  Model for Limit Order Books](https://arxiv.org/abs/2610.28753), 20 October 2026.
  Microstructure information can be decoded from frozen learned states in their
  generative model. I treat this as motivation for probing our own states, not
  evidence of improvement here. Their external-market pretrained weights are not
  used; this competition permits supplied market data only.
- Official [rules](https://wundernn.io/connectome/docs/rules),
  [submission guide](https://wundernn.io/connectome/docs/submission_guide) and
  [data overview](https://wundernn.io/connectome/docs/data_overview).
  Supplied data only; causal sequence processing; one CPU; 60 minutes; 20 MB.
  The public website returned an empty rendered document to the web reader;
  the complete supplied official documents are retained in `docs/` and were read.

The actionable gap is training coverage: recent corrections use only 305,472
original samples (32 per original fitting sequence). Complete reusable caches
contain 1,221,888 original samples. The new experiment uses all of them and
keeps the same nominal original source weighting, alongside 429,154 dense
scored rows from the separate validation fitting groups. Neither new selection
nor audit labels enter training. The final decision is frozen on selection
before one audit. Existing validation reuse and inherited holdout label exposure
are reported rather than described as independent new evidence. Actual original
source-weight mass changes by +0.038% because the additional sampled rows have
slightly different propensity weights; the per-row original multiplier is
reduced from 0.25 to 0.0625 for four times the coverage.

A second fit-only experiment adds stationary one-event innovations, standardized
with the original input training scale, and their absolute values. This does not
assume that anonymized price-like columns are raw prices or ordered depth levels.
All 1,651,042 fitting labels were checked against the exact selected timestamps.
The deployed tree reader gathers only innovation coordinates actually used in
its selected split nodes. Previous inputs are updated on every row and reset at
sequence boundaries. Hidden-only corrections form the ablation control.

Initial selection showed only tiny direct/teacher gains. Before any audit was
opened, a second correction control was added using the unchanged confirmed42
head. Both bases use the same fitting population and shallow-tree settings.
Their complete candidates are compared together on selection; only one is
frozen for the final audit. This avoids assuming that fine-tuning is necessary.
