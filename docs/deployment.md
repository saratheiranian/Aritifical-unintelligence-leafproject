# Deployment notes (role 5)

## Hugging Face account (task 3, 10 Nov)

- Hugging Face user: `Media1234`
- Logged in with `hf auth login` and a write token. The token is never committed.
- With huggingface_hub 2.x the login command is `hf auth login`; older versions used `huggingface-cli login`.
- On Windows PowerShell, activating the venv may first need
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Dry run (task 4, 10 Nov)

    python -m src.deploy_space --space-id Media1234/plant-disease-classifier --hf-model-repo Media1234/plant-disease-cnn --dry-run

Files that would be uploaded to the Space:

- `README.md` (Space settings)
- `app.py`
- `requirements.txt`
- `src/__init__.py`, `src/inference.py`, `src/models.py`, `src/transforms.py`

`examples/` and `class_examples/` are added after running `python -m src.make_app_assets`.

## Local test (task 6, 10 Nov)

- `python app/app.py --checkpoint outputs/final_model.pt` runs with Gradio 6.31 and the 99% model.
- A test leaf photo gave "Corn: Common rust" at 73%, with the top 5 chart and probability table.
- The "training images of the predicted class" gallery is empty until `python -m src.make_app_assets` is run (task 2).

## Model upload (task 6, 10 Nov)

- `python -m src.publish_model --repo-id Media1234/plant-disease-cnn --checkpoint outputs/final_model.pt`
- The model is on the Hugging Face Hub as `cnn.pt` (replaced by `resnet18.pt` on 22 Nov, see below):
  https://huggingface.co/Media1234/plant-disease-cnn

## Final model: ResNet18 (22 Nov)

- The app now runs ResNet18, the better of Amrit's two final candidates (validation accuracy 99.25% at
  epoch 12, 128x128 input, 39 classes). It was also the better of the two on field photos (see
  [docs/results.md](results.md), 18 Nov).
- Test accuracy (Amrit, `src.evaluate`): 99.13%, top-5 100%, macro F1 0.989. It was trained from ImageNet
  weights; the checkpoint stores `pretrained=False` on purpose, so the app loads the fine-tuned weights
  instead of downloading the ImageNet ones again.
- The checkpoint is Amrit's `outputs/final_resnet18/best_model.pt` (field-tested in W&B run `rbccs1x4`, see
  results.md, 18 Nov; the training run was not logged), saved locally as `outputs/resnet18.pt` and uploaded with
  `python -m src.publish_model --repo-id Media1234/plant-disease-cnn --checkpoint outputs/resnet18.pt`,
  so the Hub now has `resnet18.pt`. The old `cnn.pt` was deleted from the Hub, so the app shows only this model.
- CPU timing with the same laptop and command as in "CPU timing" below, using `outputs/resnet18.pt`:
  model load 0.25 s, first prediction 0.104 s, average of 20 predictions 0.013 s. Loading and the average
  prediction are slower than the CNN, the first prediction is slightly faster, and all are far below the
  2 s requirement. Maryam's MacBook (Apple M4) gave 0.14 s, 0.027 s and 0.006 s.
- Tested on the local app, on Render and on an iPhone: an Apple scab leaf gave Apple scab (100%), and an
  outdoor leaf gave Background without leaves (96%), the known field-photo limitation.

## Space creation blocked (10 Nov)

- The full deploy command:

      python -m src.deploy_space --space-id Media1234/plant-disease-classifier --hf-model-repo Media1234/plant-disease-cnn

  failed with `402 Payment Required`: "Static Spaces are free for everyone,
  but hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription."
- The Hugging Face documentation says that Gradio and Docker Spaces require a paid plan to create,
  and that free personal accounts in good standing can still host up to 2 Gradio Spaces on ZeroGPU
  (source: https://huggingface.co/docs/hub/en/spaces-overview). We have not tried the ZeroGPU option.
- The lecturer confirmed the problem on the KEATS Q&A forum ("Gradio tutorial"): do not buy a subscription,
  keep testing locally or in Colab, and the teaching team will clarify the deployment arrangements.

## CPU timing (issue #32, measured 10 Nov)

Measured on a Windows laptop CPU (Snapdragon X 12-core X1E80100 @ 3.40 GHz, Python 3.11,
PyTorch 2.15.0, CPU build), with `outputs/final_model.pt` and one leaf photo, using `Predictor`
from `src/inference.py`:

- Model load: 0.07 s (once, when the app starts)
- First prediction: 0.129 s
- Average over 20 predictions: 0.007 s

So the requirement of under 2 s per prediction on a laptop CPU holds. These times are for the
model only; the app adds a little time for uploading the image and showing the results.
Maryam's MacBook (Apple M4, Python 3.12, PyTorch 2.15) gave 0.013 s, 0.023 s and 0.002 s.

Command used (run from the repo root, with a leaf photo saved as `outputs/leaf.jpg`):

    python -c "import time; from PIL import Image; from src.inference import Predictor; t0=time.perf_counter(); p=Predictor('outputs/final_model.pt', device='cpu'); t1=time.perf_counter(); img=Image.open('outputs/leaf.jpg').convert('RGB'); p.top_k(img,5); t2=time.perf_counter(); [p.top_k(img,5) for _ in range(20)]; t3=time.perf_counter(); print(f'Model load: {t1-t0:.2f} s'); print(f'First prediction: {t2-t1:.3f} s'); print(f'Average of 20 predictions: {(t3-t2)/20:.3f} s')"


## Colab demo (17 Nov)

The teaching team's GAP_ML_Tools guide gives two deployment routes instead of a Space: Colab for
demo day (temporary public link) and Render.com for a permanent link. The Colab route works:

- Notebook: `notebooks/colab_demo.ipynb`. Open it in Colab, run cell 1 once, then cell 2. Running cell 1 again does not clone the repo a second time, and after Runtime > Restart session only cell 2 is needed.
- Cell 1 clones the repo and installs `app/requirements.txt`. Cell 2 loads the model from
  `Media1234/plant-disease-cnn` (via `HF_MODEL_REPO`) and starts the app with `share=True`.
- Gradio prints a public `https://....gradio.live` link that works from any network, but only while the
  notebook runs: free Colab stops after a while idle and
  after at most about 12 hours, and the link changes on every start. So start it just before the demo
  and share the link (or a QR code) only after the last start.
- Tested from an iPhone on 17 Nov: a tomato leaf photo gave Tomato: Early blight (80%).
- The example gallery and the "training images of the predicted class" were empty in Colab at first,
  because `app/examples` and `app/class_examples` are not in Git. They are now also in the Hugging Face
  repo, and the app downloads them at start-up (PR #55).
- Retest with ResNet18 (29 and 30 Nov): cell 2 downloaded `resnet18.pt` and the 129 example images, and
  the app header showed resnet18. On 29 Nov Gradio could not create the public link ("Could not create
  share link"; the log showed `x509: certificate has expired or is not yet valid`, from Gradio's share
  server, not our code), so the app only ran inside the notebook. On 30 Nov the same notebook gave a
  working `https://....gradio.live` link: on an iPhone the Apple: Black rot example gave Apple: Black rot
  (100%), with the captioned examples and the training images of the predicted class. If the link fails
  on demo day, use the Render link instead (open it a few minutes early, because it may need 1 to 2
  minutes to wake up).

## Phone test (17 Nov)

The local app (`GRADIO_SERVER_NAME=0.0.0.0`) opened on an iPhone over the KCL Wi-Fi:

| Test | Result |
|---|---|
| Layout | Fits the screen in one column |
| Example image (grape) | Grape: Esca (Black Measles), 100% |
| Hand photo | Background without leaves, 99.9% |
| Batch with two photos (tomato leaf, cat) | Tomato: Early blight; Background without leaves |
| About tab | Readable, shows the PlantDoc limitation |

Wide tables do not fit on a phone: the Probabilities table and the Batch table's probability and
"Low confidence" columns need a sideways swipe.

Real-leaf photo (17 Nov, Colab link on an iPhone): a dry maple leaf held in a hand outdoors, with
fallen leaves behind it, gave Background without leaves (54%), then Corn: Cercospora leaf spot (25%).
Maple is not one of the 39 classes, and the photo is a field photo, so this matches the PlantDoc
result. The low-confidence warning did not appear, because 54% is just above the 50% threshold.

## Render (permanent link, 18 Nov)

Live at https://plant-disease-classifier-7w10.onrender.com (Render free web service).

- Source: the public GitHub repo, branch `main` (no auto-deploy: press "Manual Deploy" after changes).
- Build: `pip install -r app/requirements.txt`. Start: `python app/app.py`.
- Environment: `PYTHON_VERSION=3.11.10`, `HF_MODEL_REPO=Media1234/plant-disease-cnn`,
  `GRADIO_SERVER_NAME=0.0.0.0`, `GRADIO_SERVER_PORT=10000`.
- Example images: `app/examples/` and `app/class_examples/` are git-ignored, so they are also in the
  Hugging Face repo, and the app downloads them at start-up when `HF_MODEL_REPO` is set.
  To upload them again after `python -m src.make_app_assets`, run
  `python -m src.publish_model --repo-id Media1234/plant-disease-cnn --checkpoint outputs/resnet18.pt --with-examples`.
- Free plan: 0.1 CPU and 512 MB RAM, which is enough for ResNet18. It sleeps after 15 minutes without
  visitors, so the first visit after that takes 1 to 2 minutes. Flagged predictions are saved on Render's temporary disk, so they are lost when the app sleeps, restarts or is redeployed.
- Tested on 18 Nov from a laptop and an iPhone. The same tomato photo as in the Colab test gave
  Tomato: Early blight (80.2%), the same as on Colab. A Google photo of a tomato sprig with several
  leaflets gave Raspberry: healthy (79%), another case of a photo unlike the single-leaf training images.

## Next

- After the code freeze: tag the code (e.g. `demo-v1`) and clone that tag in the notebook, so a change to
  `main` on demo day cannot change the demo.
