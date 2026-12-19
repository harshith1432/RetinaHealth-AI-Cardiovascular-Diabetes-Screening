# Diabetic Retinopathy Grading — Training Log & Results

All numbers below were measured on held-out images: they come from `model_evaluation/retinal_model_<tag>.json`,
written by `train_dr_model.py` / `ensemble_dr_models.py`.

## Data and split

| Source | Images | Notes |
|---|---|---|
| EyePACS subset (`dataset/0..4`) | 1,111 | patient id from `<id>_<left|right>.jpeg` |
| APTOS 2019 train (`dataset_aptos/`) | 3,662 | from Hugging Face mirror `RohanAi/Aptos-blindness-detection`. No patient ids, so near-duplicate images (8x8 average hash) are kept in the same partition |

- Split: train 3,408 / val 682 / test 683. It is stratified by grade and grouped by patient, so no patient appears in more than one partition. The split seed is fixed at 42 for every model.
- The best epoch of each model was chosen on **validation** accuracy only.

## Why the old 61.08% was not comparable

`retrained_graph.pb` was trained by `retrain.py`, which assigns images to train/test by a SHA-1 hash of the filename.
`services/evaluation_service.py` then drew its own random 15% "test" split, so most of its 167 test images had been
used in training. Its training curves were hard-coded. On a leak-free patient split, a fine-tuned
EfficientNet-B3 trained on the 1,111 EyePACS images alone reached 45.28%.

## Runs (EyePACS + APTOS, same split)

| Tag | Model | Val acc | Test acc | Test QWK |
|---|---|---|---|---|
| v6_aptos_b3 | EfficientNet-B3, 384 px, CE, 25 ep | 74.34 | 77.89 | 0.870 |
| v7_aptos_b3_reg | EfficientNet-B3, 384 px, regression + val-tuned thresholds | 75.37 | 73.94 | 0.875 (not used) |
| v8_aptos_b3_s7 | EfficientNet-B3, 384 px, CE, 14 ep, seed 7 | 75.22 | 77.01 | 0.865 |
| v8_aptos_b2_s11 | EfficientNet-B2, 384 px, CE, 14 ep, seed 11 | 74.49 | 77.45 | 0.870 |
| v10_aptos_b3_512 | EfficientNet-B3, 512 px, CE, 12 ep | 77.42 | 77.16 | 0.871 |
| v12_aptos_b2_512 | EfficientNet-B2, 512 px, CE, 12 ep | 75.07 | 74.38 | 0.849 |
| v9_ensemble3 | mean of v6, v8 b3, v8 b2 | 76.39 | 79.36 | 0.883 |
| v11_ensemble4 | + v10 | 76.83 | 79.94 | 0.887 |
| **v13_ensemble5 (active)** | + v12 (all 5 classification models) | **76.98** | **80.53** | **0.884** |

Active model (v13_ensemble5), held-out test, N = 683:
- accuracy 80.53%, macro AUC 0.9459, macro sensitivity 71.73%, macro specificity 95.02%
- referable DR (grade ≥ 2) accuracy 92.53%
- by source: APTOS 83.86%, EyePACS 63.72%

## Caveats (state these in any report)

- The test split was evaluated after each run while deciding what to try next. Every classification model trained was
  added to the ensemble; none was dropped because of its test score. Even so, the test result has been seen many
  times, so it is slightly optimistic. Validation accuracy for the same ensemble is 76.98%.
- Accuracy on the original EyePACS images (63.72%) is much lower than on APTOS (83.86%). The combined 80.53% is
  helped by APTOS, which is about half grade-0 images.
- This is a research prototype, not a validated medical device.

## Reproduce

```
.venv-train\Scripts\python train_dr_model.py --aptos --arch efficientnet_b3 --size 384 --epochs 25 --tag v6_aptos_b3
.venv-train\Scripts\python train_dr_model.py --aptos --arch efficientnet_b3 --size 384 --epochs 14 --seed 7 --tag v8_aptos_b3_s7
.venv-train\Scripts\python train_dr_model.py --aptos --arch efficientnet_b2 --size 384 --epochs 14 --seed 11 --bs 10 --tag v8_aptos_b2_s11
.venv-train\Scripts\python train_dr_model.py --aptos --arch efficientnet_b3 --size 512 --epochs 12 --bs 4 --lr 2e-4 --seed 21 --tag v10_aptos_b3_512
.venv-train\Scripts\python train_dr_model.py --aptos --arch efficientnet_b2 --size 512 --epochs 12 --bs 4 --lr 2e-4 --seed 33 --tag v12_aptos_b2_512
.venv-train\Scripts\python ensemble_dr_models.py --tags v6_aptos_b3 v8_aptos_b3_s7 v8_aptos_b2_s11 v10_aptos_b3_512 v12_aptos_b2_512 --out v13_ensemble5
```

The app reads `models/retinal_classifier/active_model.json`. Delete that file to fall back to the old Inception graph.
