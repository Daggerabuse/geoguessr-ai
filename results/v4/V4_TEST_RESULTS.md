# V4 test results (recipe B; OSV-5M official test split)

Written by `scripts/analysis/v4_test_report.py`. Gap = StreetCLIP − L/14-336 GeoScore on the same
images. Δ = fine-tuned gap − frozen gap. The margin is 40 GeoScore, α = 0.05.
CIs: paired creator-cluster bootstrap, 10000 resamples, seed 42. The CIs are not
adjusted for multiplicity. Sequence-cluster p-values are a sensitivity column and decide nothing.

## Pre-registration

- `configs/v4_test_prereg.json`, sha256 `e0fcbaf9397998b18767559a284e527f1043f7c31ea5097efbcd5262f21449cd`
- Commit `bf328eb96d9765108b82915c0029a254eea9e22d`; training commit `9db076b5f9aeb126b920dafae83dfe1483c054a1`
- First test session started 2026-11-28T21:47:51Z
- Kaggle notebook of the test pass: <https://www.kaggle.com/code/daggerabuse/geoguessr-ai-v4-pre-registered-test-pass>

## Outcomes

- **500K: kept**. Caveat: with sequence clusters instead of creator clusters, the label would be *narrowed, within the margin* (P1 Holm p 0.0076 instead of 0.1688). Creator clusters were pre-registered to decide; sequence clusters decide nothing.
- **50K: inconclusive**

## Primary family (Holm over 3)

| id | test | estimate | 95% CI | 90% CI | p | Holm p | Holm p < 0.05 | seq. Holm p (sensitivity) | prereg outcome label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1/change/500K | two_sided | -8.7 | [-18.6, +1.2] | [-17.1, -0.3] | 0.0844 | 0.1688 | no | 0.0076 | 500K: **kept** |
| P2/keep/500K | tost | -8.7 | [-18.6, +1.2] | [-17.1, -0.3] | 0.0001 | 0.0003 | yes | 0.0003 | 500K: **kept** |
| P3/change/50K | two_sided | +4.5 | [-8.9, +18.2] | [-6.8, +16.1] | 0.5243 | 0.5243 | no | 0.1954 | 50K: **inconclusive** |

## Secondary family (its own Holm over 6; never changes a primary verdict)

| id | test | estimate | 95% CI | 90% CI | p | Holm p | Holm p < 0.05 | seq. Holm p (sensitivity) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1/keep/50K | tost | +4.5 | [-8.9, +18.2] | [-6.8, +16.1] | 0.0001 | 0.0006 | yes | 0.0006 |
| S2/reversed/500K | below_zero | +47.6 | [+34.1, +60.5] | [+36.3, +58.6] | 1.0000 | 1.0000 | no | 1.0000 |
| S3/reversed/50K | below_zero | +90.2 | [+69.2, +113.0] | [+72.6, +109.0] | 1.0000 | 1.0000 | no | 1.0000 |
| S4/fine_tuned_gap/50K-500K | two_sided | +42.6 | [+19.6, +67.5] | [+22.9, +63.1] | 0.0002 | 0.0010 | yes | 0.0010 |
| S5/change/50K-500K | two_sided | +13.3 | [-0.9, +27.9] | [+1.4, +25.4] | 0.0670 | 0.2680 | no | 0.0120 |
| S6/change/hybrid/50K | two_sided | +10.4 | [-1.6, +22.5] | [+0.3, +20.5] | 0.0890 | 0.2680 | no | 0.0198 |

`S1` never yields the label *kept* (pre-registered), whatever its p-value.

Claims, as pre-registered:

- `P1/change/500K`: the gap changes at N=500000: fine-tuned gap - frozen gap != 0
- `P2/keep/500K`: the gap is kept at N=500000: |fine-tuned gap - frozen gap| < 40
- `P3/change/50K`: the gap changes at N=50000: fine-tuned gap - frozen gap != 0
- `S1/keep/50K`: |fine-tuned gap - frozen gap| < 40 at N=50000. Moved out of the primary family before test because its expected power is about zero; it never yields the label 'kept'
- `S2/reversed/500K`: the fine-tuned gap is < 0 at N=500000
- `S3/reversed/50K`: the fine-tuned gap is < 0 at N=50000
- `S4/fine_tuned_gap/50K-500K`: fine-tuned gap(N=50000) - fine-tuned gap(N=500000) != 0
- `S5/change/50K-500K`: the gap change at N=50000 differs from the gap change at N=500000
- `S6/change/hybrid/50K`: the gap changes at N=50000 under hybrid_zeroshot, with V3's frozen m and k

## Exploratory: test GeoScore per model (outside the pre-registration)

**Exploratory, not pre-registered:** no hypothesis, no p-value, no multiplicity correction, no verdict.
Frozen = V3's frozen hits, fine-tuned = V4 recipe B. B − V3 is the paired per-image difference with a 95%
creator-cluster bootstrap interval (10000 resamples, seed 42); it does not cover
training seeds. Pairs are frozen / fine-tuned.

| predictor | N | backbone | frozen | fine-tuned | B − V3 [95% CI] | median km | acc 25 km | acc 200 km | acc 750 km |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cell_zeroshot | 50000 | streetclip | 2818 | 2793 | -25.3 [-45.7, -5.1] | 651 / 661 | 0.030 / 0.032 | 0.236 / 0.244 | 0.535 / 0.531 |
| cell_zeroshot | 50000 | clip_l14_336 | 2733 | 2703 | -29.9 [-51.2, -9.5] | 708 / 721 | 0.029 / 0.031 | 0.227 / 0.234 | 0.516 / 0.510 |
| cell_zeroshot | 500000 | streetclip | 3272 | 3311 | +39.0 [+25.4, +52.9] | 368 / 348 | 0.052 / 0.055 | 0.369 / 0.378 | 0.659 / 0.669 |
| cell_zeroshot | 500000 | clip_l14_336 | 3216 | 3263 | +47.7 [+35.6, +60.3] | 396 / 376 | 0.049 / 0.052 | 0.353 / 0.366 | 0.644 / 0.656 |
| hybrid_zeroshot | 50000 | streetclip | 2892 | 2873 | -19.0 [-47.2, +8.0] | 626 / 627 | 0.073 / 0.085 | 0.260 / 0.277 | 0.545 / 0.540 |
| hybrid_zeroshot | 50000 | clip_l14_336 | 2789 | 2760 | -29.4 [-54.5, -4.7] | 694 / 700 | 0.070 / 0.081 | 0.248 / 0.264 | 0.519 / 0.514 |

| predictor | N | frozen gap | fine-tuned gap | Δ |
| --- | --- | --- | --- | --- |
| cell_zeroshot | 50000 | +85.6 | +90.2 | +4.5 |
| cell_zeroshot | 500000 | +56.3 | +47.6 | -8.7 |
| hybrid_zeroshot | 50000 | +102.9 | +113.3 | +10.4 |

## Exploratory: dev next to test (`cell_zeroshot`, point estimates)

Dev intervals are in `docs/V4_FEASIBILITY.md`, section 5c.

| N | quantity | dev_unseen | dev_seen | test |
| --- | --- | --- | --- | --- |
| 50000 | frozen gap | +156.2 | +139.1 | +85.6 |
| 50000 | fine-tuned gap | +151.5 | +209.1 | +90.2 |
| 50000 | Δ | -4.8 | +69.9 | +4.5 |
| 500000 | frozen gap | +55.7 | +49.6 | +56.3 |
| 500000 | fine-tuned gap | +27.3 | +52.9 | +47.6 |
| 500000 | Δ | -28.4 | +3.2 | -8.7 |

**Dev vs test at 50K (post-hoc, descriptive).** dev_seen misled on the gap change: it showed Δ = +70, while test has +5. dev_unseen (-5) was close to test, although its interval was too wide to settle anything. The fine-tuning cost was much smaller on test (25–30 GeoScore) than on dev_unseen (170–174) or dev_seen (86–156), so dev_unseen did not track test on that.

## Reproduction and integrity checks (all passed, otherwise this file is not written)

| model | dev images | top-1 cell same | minimum | result |
| --- | --- | --- | --- | --- |
| k4_B_full_50k_streetclip | 2000 | 1.0000 | 0.99 | pass |
| k4_B_full_50k_clip_l14_336 | 2000 | 1.0000 | 0.99 | pass |
| k5_B_full_500k_streetclip | 2000 | 1.0000 | 0.99 | pass |
| k5_B_full_500k_clip_l14_336 | 2000 | 1.0000 | 0.99 | pass |

- The dev check of all four models passed before any model read the test split.
- All four models scored 210,122 images, each test id once.
- Both 50000 hybrids completed; fallback share at most 0.000090.
- The 6 V3 comparator hit files (local copy) reproduce V3's committed table.
- `v4_test.py` and the rest of `src/geoguessr_ai/` are unchanged since the pre-registration commit.
- Job 6 (seed 43) finished after the pre-registration commit.
- All 9 tests are evaluable; `--missing-as-p1` was not used.
- Recomputing the analysis locally from the per-image files reproduces both tables and the labels.

## Limitations (declared before test)

- V4 gaps are NOT comparable to V3's H1: H1 is the hybrid_zeroshot gap, the V4 primary predictor is cell_zeroshot (top-1 cell centroid).
- Recipe B was chosen after seeing recipe A's dev results, and its lr search ended at the low edge of the extended grid (grid_edge).
- V3's test values for the frozen comparators exist and are published, so the fine-tuned vs frozen contrasts are not blind on the frozen side.
- The V3 comparators were selected on dev_seen; the V4 lr was selected on dev_unseen.
- The contrast is the adapter update under this augmented schedule; nothing separates the effect of the augmentation.
- N and repetition are confounded: both runs see the same number of images, so 50K sees each image about 10 times and 500K once.
- The CIs cover images and creators, not training seeds. One seed per model; job 6 (seed 43, 50K) is descriptive and never goes to test.
- The hybrid uses V3's m and k, which were selected for the frozen encoder, not re-selected.
- LoRA adapts the last 12 of 24 blocks only.
