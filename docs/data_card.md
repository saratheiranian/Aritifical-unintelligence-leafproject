# Data card: PlantVillage (39 classes)

Numbers come from `python -m src.split_data`, `src.eda` and `src.data_quality` (3 Nov 2026). This card feeds report
section 2 and the Responsible AI paragraph.

## Source

- Hugging Face dataset: [`DScomp380/plant_village`](https://huggingface.co/datasets/DScomp380/plant_village),
  loaded with `datasets.load_dataset(..., split="train")` (the only split provided).
- Original collection: the PlantVillage project. Cite Hughes, D.P., Salathé, M.: An open access
  repository of images on plant health to enable the development of mobile disease diagnostics.
  arXiv:1511.08060 (2015).
- Licence: CC0 1.0 (public domain), as stated on the Hugging Face dataset card. The card gives no
  source, citation or collection details; the class names and the extra "Background without leaves"
  class match the 39-class version of PlantVillage that is widely used in the literature.
- We do not redistribute the images: the repository only stores code and split indices.

## Contents

- 55,447 RGB leaf photos, 39 classes: 38 crop/disease combinations across 14 crops, plus
  "Background without leaves".
- One label per image (`label` column, a ClassLabel).
- Image sizes: 54,304 at 256x256 and 1,143 at 256x192 (all resized to 128x128 for training).
- Colour modes: all 55,447 images are RGB.

## Class balance

- Strongly imbalanced: from 152 images (Potato healthy) to 5,507 (Orange Haunglongbing), about 36x.
- Other small classes: Apple cedar rust (275), Peach healthy (360), Raspberry healthy (371),
  Tomato mosaic virus (373).
- Mitigations available: the stratified split keeps every class in every split, macro F1 is reported
  next to accuracy, and `--balanced-sampler` trains with every class drawn equally often.

## Split

- Stratified 70/15/15 train/validation/test with seed 42: 38,812 / 8,317 / 8,318 images.
- Largest difference between a class's share in any split and in the full dataset: 0.0001.
- The exact row indices of each split are stored as the ClearML Dataset `plant_village_split`
  (`python -m src.register_dataset`), ClearML Dataset ID `7d1a35d50f2d4fab994f3761743d0c57`.

## Quality checks (`python -m src.data_quality`)

| Check | Result |
| --- | --- |
| Duplicate groups (same perceptual hash) | 30 groups, 68 images |
| Duplicates spread across train/val/test (leakage) | 14 groups (under 0.1% of the test set) |
| Duplicates with conflicting labels | 0 groups |
| Very dark (< 40), very bright (> 215) or low-contrast (< 15) images | 405 (0.7%) |
| Class with the lowest / highest mean brightness | Corn Common rust, 91.5 / Corn healthy, 148.1 |

## Preprocessing

- Resize to 128x128 (configurable with `--img-size`) and normalise with the ImageNet mean and std.
- Training only, chosen with `--augment`:
  - `none`: no random changes.
  - `basic` (default): random horizontal flip, rotation up to 15°, colour jitter ±20%.
  - `strong`: random crop of 70-100% of the image, horizontal and vertical flips, rotation up to
    30°, colour jitter ±40% with a small hue shift, Gaussian blur on 30% of images. Meant to
    break the link between lighting and class (class brightness ranges from 91 to 148) and to
    make lab photos look more like field photos.
  - `noise`: everything in `strong`, plus Gaussian noise (standard deviation drawn between 0 and
    25 on the 0-255 scale) on half of the images. Added after the robustness test found noise to
    be every model's main weakness: on the 25% subset it raised accuracy at noise 25 from 47% to
    77%, with clean accuracy within 2 points (one run each; see `docs/results.md`, 16 Nov).
    The training noise is added after the resize to 128x128, whereas `src/robustness.py` adds its
    noise to the full-size photo before the resize, which averages much of it away (test noise 25
    is left with a standard deviation of about 8 at 128x128). So "0 to 25" here and "noise 25" in
    the robustness table are different strengths. Only Gaussian noise was tested.
- Validation and test images are only resized and normalised.
- Results of the levels: see `docs/results.md` (4 Nov).

## Known limitations and biases

- Lab conditions: mostly single leaves on plain backgrounds, photographed in a controlled setting.
  Field photos (several leaves, soil, shadows, other plants) look very different. Measured on 236
  PlantDoc field photos of 27 shared classes, the final model (ResNet18) reaches only 16.9% accuracy
  (macro F1 0.181, chance 2.6%) and the 99% CNN 14.4%; see "Field-photo test" below. This is the
  most important limitation.
- Closed set: any photo is mapped to one of the 39 classes, even a plant that is not in the dataset
  (the final ResNet18 classified Media's photo of a maple leaf as "Background without leaves" with
  99.9% confidence and no low-confidence warning; see results.md, 26 Nov).
- Imbalance: rare classes have fewer training examples, so their scores are less reliable.
- Geography and varieties: the Hugging Face card does not say where or how the images were taken.
  The original PlantVillage photos were taken at agricultural research stations in the USA
  (Hughes and Salathé, 2015), so other regions, varieties and growing conditions are not covered.
- Near-duplicates: 30 groups of identical-looking images, 14 of them split across train/val/test; too few to change the results, so they were kept.
- Mean brightness varies between classes, even within one crop: Corn Common rust averages 91.5
  and Corn healthy 148.1 (`outputs/eda/quality_brightness_per_class.csv`). The model could partly
  learn lighting rather than disease symptoms; colour jitter in training reduces this risk.

## Field-photo test (PlantDoc, `python -m src.field_test`)

- Source: PlantDoc test split (Singh, D. et al.: PlantDoc: A Dataset for Visual Plant Disease
  Detection. CoDS-COMAD 2020), CC BY 4.0, cloned into `data/PlantDoc` (not committed).
- 236 cropped leaf photos taken in real conditions; 27 of its folders map to our classes
  (table in `src/field_test.py`). Used only for testing, never for training.
- Results (lab = PlantVillage test, 8,318 images; field = PlantDoc test, 236 images):

  | Model | Lab acc | Lab macro F1 | Field acc | Field acc, shared classes | Field top-5 | Field macro F1 | Classes never recognised |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | **ResNet18, final model** | 99.1% | 0.989 | **16.9%** | **21.6%** | **51.7%** | **0.181** | 11 of 27 |
  | CNN from scratch (99% model) | 99.0% | 0.986 | 14.4% | 17.8% | 40.7% | 0.128 | 13 of 27 |
  | CNN from scratch, depth 5 | 98.6% | 0.980 | 13.1% | 17.8% | 44.9% | 0.145 | 10 of 27 |

  Lab results: ResNet18 from Amrit's `src.evaluate` run, depth 5 from Sara's (27 Nov). Field results
  and W&B run IDs: `docs/results.md` (10 and 18 Nov).
- The final model (ResNet18, pretrained on ImageNet) is the best on field photos on every measure,
  but its lead in accuracy is 6 photos out of 236. Neither ResNet18 nor the depth-5 CNN recognises
  Apple cedar rust, Apple healthy, Grape black rot or four Tomato classes (bacterial spot, yellow leaf
  curl virus, mosaic virus, healthy). The 99% CNN is best on large, distinctive lesions (Corn common
  rust, Squash powdery mildew) and never recognises the healthy leaves of Tomato, Cherry, Peach,
  Soybean and Strawberry.
- Fine-tuning the 99% CNN on 1,972 PlantDoc training photos raised field accuracy to 22.9% but cut
  lab accuracy to 85.7% (`docs/results.md`, 12 Nov), so it is reported but not deployed.
- Intended use therefore: a demonstration on PlantVillage-style photos (single leaf, plain
  background), not a diagnosis tool for farmers. The app should say so next to the upload box.
