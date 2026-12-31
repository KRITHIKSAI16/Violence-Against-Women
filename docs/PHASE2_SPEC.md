# Phase II architectures A and B: condensed specification

Source: "VAW Phase II latent-discovery architecture" (PDF, 48 pages, Dec 28 2026; kept outside the repo). This page is the working summary; the PDF wins if they differ. Where the notebooks deviate from the PDF, `docs/DECISIONS.md` and `archA/README.md` say so.

## Idea
Learn what normal footage looks like without violence labels, then ask which learned features rise before known onsets. The model forecasts the future latent state of the scene; **surprise** (error of the prediction made one step earlier) and **latent speed** are causal signals. Labels are used only after the label-free stages: for offline discovery (which features precede onsets) and for the small readout.

## Architecture A (folder `archA/`)
1. **Edge gate** (tiny, about 57 k parameters here): YOLOv8n-pose + ByteTrack + identity stitching; distilled from the server model's surprise; threshold for >= 95% onset recall on Tier A onsets; 10 s pad; 5% random audit segments.
2. **Server, frozen encoder** (InternVideo2-1B; V-JEPA 2 / X-CLIP fallback): 1.6 s windows (8 frames, 224 px) at a 0.8 s stride. Tokens: global, background (outside every person box), per person (RoI pooling or crop).
3. **Causal centring**: subtract the running mean of the previous 25 s of the same clip plus a train-mean prior per dataset and resolution bucket (style control; nothing from the future).
4. **Entity-relation encoder** (per-person GRU, pair GRU for the top-4 pairs, attention pooling to a scene state h_t) and a **future-latent predictor** (2-layer causal transformer; residual targets at +0.8 / 1.6 / 2.4 s and coarse 2-5 s, 5-10 s means). It must beat copy-last and camera-average.
5. **Top-k sparse autoencoder** (4096 features, k = 16, auxiliary dead-feature loss) on the scene states.
6. **Offline discovery**: per lead bin, stratified AUROC against matched controls (dataset, resolution), analytic Mann-Whitney p-values, FDR, replication on held-out cameras, style-residual check, **shuffled-onset negative control** (the funnel reports how many features pass with shuffled onsets). Motifs, concept probes against hand features, naming sheet (two blind namers).
7. **Readout over the surviving features F\***: additive (monotone R2 <= R5 <= R10 by increments), black-box GRU for comparison, optional plausibility loss, guard for unfamiliar states.
8. **Alert policy**: K-of-N with cooldown; **threshold from a false-alarm budget per hour** on validation Normal footage (never F1).
9. **Explanations**: additive contributions, evidence bank (cosine nearest cases), counterfactuals, templated sentence, overlay clip that ends at the alert; six faithfulness tests (deletion / insertion, randomisation, seed stability, person test, human check, coverage). If deletion fails, no cards.

## Architecture B (folder `archB/`, reuses A's trunk)
- **Multi-scale memory**: episode token every 4 s (5 fast states), long token every 16 s (4 episodes); a 2-layer transformer over the last 15 episode tokens plus 3 fast states gives the slow state H_t.
- **Slow SAE** (2048 features, k = 8); **pair memory** GRU (hidden 128); **camera baseline** (running mean and covariance, Mahalanobis distance).
- **Early-warning score S_t** trained by multiple-instance pre-onset ranking; WATCH / ALERT states need 8 s sustained.
- **Supported-lead table**: a lead is claimed only if enough clips support it (ExtrAnom clips are short).

## Evaluation
- **Lead-Time AUC** (spec 8.2): area over leads 0..L_max of AUC_l, where an alert l seconds before onset counts as a hit and negatives are scored on the whole clip. Floor is not 0.5 for late-only detectors; always compare with baselines under the same protocol.
- Tier A (human / dataset onsets) and Tier B (pseudo onsets) are reported separately. Baselines in the same protocol: style-only, length-only, Algorithm 1 (hand pair score), hand-feature GBM, black-box GRU.
- Women-focused report slices by crime category (gender is never an input).
- Test set: UCF official test videos and the ExtrAnom holdout; touched once.

## LoRA (extra GPU)
Ladder: frozen -> better use of frozen features -> small adapter -> LoRA (rank 8, alpha 16, last 4 then 8 blocks, lr 1e-4) -> full fine-tuning (not recommended). Label-free teacher / student with degraded video for the student and a distillation term. Adopt only if all four conditions hold (Lead-Time AUC up with a paired-bootstrap interval above zero; style probe not more accurate; gate recall not lower; cross-dataset not worse).

## Milestones (paper-critical first)
Audit, style control and baselines -> predictor beats trivial -> discovery with negative control -> additive readout and false-alarm budget -> B memory and early warning -> explanations -> learned gate -> LoRA (only if the one-day test shows room).
