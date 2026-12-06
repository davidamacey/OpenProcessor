# Model card: identity_text_detector (licence plate detector)

A small object detector that finds vehicle licence plates in a photo or in the cut of one vehicle. It is
one stage of plate reading in OpenProcessor: this model finds the plate box, then the text readers read
the characters inside it.

## Intended use

Finding and reading plates in **your own photos**, so a person can search and browse their library by
plate text. It is **not** for surveillance, for tracking vehicles or people, or for looking up who owns a
vehicle. The release carries no data about owners and the project builds no such lookup.

## What it is

- Architecture: YOLO26n (NMS-free head), one class (the plate). Input 640 x 640, one fused output
  `[300, 6]` (`x1, y1, x2, y2, score, class`), the same head as the other YOLO26 detectors of the project.
- Base weights: `yolo26n.pt` of the Ultralytics assets release `v8.4.0` (SHA-256
  `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`, AGPL-3.0).
- Format: ONNX (the file `identity_text_detector.onnx` of this release). OpenProcessor builds a TensorRT FP16
  engine from it on the machine that will run it; engines are not portable between GPUs or TensorRT versions.

## Licence

- **AGPL-3.0.** Ultralytics' terms put models trained with its code under AGPL-3.0
  (https://www.ultralytics.com/license), which is compatible with OpenProcessor's AGPL-3.0-or-later. The
  licence text is in `identity_text_detector.LICENSE.txt`. Anyone who wants closed use of the weights needs an
  Ultralytics Enterprise licence.
- **Training images:** Open Images V7 images whose own licence is CC BY 2.0, with the V7 annotations (CC BY
  4.0, Google LLC). Each image's author and original URL are in `identity_text_detector.ATTRIBUTION.csv`,
  released with the weights.
- This card asserts nothing more about whether trained weights are an adaptation of the training images. The
  law differs by country; the attribution file is released so the credit is complete.

## Training data

Open Images V7, class "Vehicle registration plate". An image is kept only when a person verified the class
present, its licence is CC BY 2.0 and it is not a group box. Each kept image gives the whole frame plus one cut
per car, truck, bus or motorcycle box that holds a plate.

| Split | Frames | Frame boxes | Cuts | Cut boxes |
|---|---|---|---|---|
| train | 5,368 | 7,849 | 5,855 | 6,864 |
| validation | 724 | 985 | 841 | 1,034 |
| test | 2,065 | 2,835 | 2,449 | 2,966 |

No private photo, no CCPD and no other dataset was used.

## Recipe

Ultralytics 8.4.220, the project's `nano` profile (MuSGD, lr0 0.0054, batch 64, mosaic 0.909), 100 epochs with
patience 20, seed 20261205, image size 640. Early stopping ended the run at epoch 58; the best epoch was 38
(about one hour on one RTX A6000).

## Results

Registered bars, fixed before training (full method and numbers: `docs/research/identity_text_detector_eval.md`).
Operating point: confidence floor **0.5022**, the highest floor with recall 0.90 on the validation cuts, fitted once.

| Bar | Result |
|---|---|
| Test cuts, recall at least 0.90 | 0.9024 (1,950 of 2,161 plates at least 16 px high) |
| Test cuts, precision at least 0.90 | 0.9788 corrected for plates the labels miss (raw 0.9611) |
| OpenALPR 444 photos, recall at least 0.95 | 0.9506 (404 of 425 plates at least 16 px high) |

mAP50 0.8818 and mAP50-95 0.5930 on the test split (information, not a bar). Both recall bars are met by a
hair on the point value; one training run was done, so run-to-run spread is not measured.

## Known limits

- **Country mix.** Open Images is not balanced by country; plate styles that are rare there are found less
  often.
- **Small plates.** Plates under 16 px high at the 640 px input are neither required nor reliable. The
  readers need about 32 px of plate height to read well, so OpenProcessor only reads plates at least 32 px
  high, on vehicles at least 534 px wide.
- **Night photos, blur and heavy angles** are under-represented and give more misses.
- The labels of Open Images are not exhaustive, so some "false positives" at the floor are real plates.
