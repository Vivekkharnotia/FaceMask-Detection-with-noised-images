# Face Mask CNN With Blur Training

This project trains a CNN to classify faces as `with_mask` or `without_mask`. It can train on clean images, Gaussian blur images, motion blur images, or a merged dataset containing both clean and blurred images.

## Dataset Layout

The training script expects this folder structure:

```text
merged_dataset/
  train/
    with_mask/
    without_mask/
  test/
    with_mask/
    without_mask/
```

## Install

Install Python 3.10 or newer, then install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Create Blur Dataset

Create blurred and noisy images from the original `data` folder:

```bash
python create_blur_dataset.py
```

This keeps the same class layout and writes images to `blur_dataset`:

```text
data/train/with_mask/image.jpg
data/train/without_mask/image.jpg
data/test/with_mask/image.jpg
data/test/without_mask/image.jpg
```

becomes:

```text
blur_dataset/train/with_mask/blur_image.jpg
blur_dataset/train/without_mask/blur_image.jpg
blur_dataset/test/with_mask/blur_image.jpg
blur_dataset/test/without_mask/blur_image.jpg
```

You can control the blur and noise strength:

```bash
python create_blur_dataset.py --min-radius 2 --max-radius 5 --noise-std 15 --overwrite
```

## Merge Datasets

Merge `data` and `blur_dataset` into one training dataset:

```powershell
python merge_datasets.py --overwrite
```

This creates:

```text
merged_dataset/
  train/
    with_mask/
    without_mask/
  test/
    with_mask/
    without_mask/
```

## Train

Train the model on `merged_dataset`:

```powershell
python app.py train
```

The trained model is saved to:

```text
models/blur_mask_cnn.keras
```

Every epoch checkpoint is saved to:

```text
models/checkpoints/
```

Because this project is inside your `OneDrive` folder, these files can sync to the cloud automatically when OneDrive sync is enabled.

You can choose another cloud folder:

```bash
python app.py train --checkpoint-dir "C:/Users/Smily/OneDrive/Desktop/Projects/Facemask2/models/checkpoints"
```

For Google Colab, save to Google Drive after mounting Drive:

```bash
python app.py train --checkpoint-dir "/content/drive/MyDrive/facemask_checkpoints"
```

The class order is saved to:

```text
models/labels.json
```

Training uses class weights by default so the larger class does not dominate learning. This is useful when one class has many more images than the other.

You can change training settings like this:

```powershell
python app.py train --epochs 25 --batch-size 32 --image-size 128
```

## Save Training Logs

Epoch metrics are saved automatically during training:

```text
models/logs/training_metrics.csv
models/logs/training_history.json
```

To save the full terminal output too, first create the logs folder:

```powershell
New-Item -ItemType Directory -Force models/logs
```

Then train with `Tee-Object`:

```powershell
python app.py train 2>&1 | Tee-Object -FilePath "models/logs/training_terminal_$(Get-Date -Format yyyyMMdd_HHmmss).txt"
```

This saves everything printed in the terminal, including epoch progress, accuracy, validation accuracy, loss, checkpoint messages, and errors.

To append a new training run to the same CSV metrics file:

```powershell
python app.py train --append-log
```

To view TensorBoard charts:

```powershell
python -m pip install tensorboard
python app.py train --tensorboard
tensorboard --logdir models/logs/tensorboard
```

## Predict

```powershell
python app.py predict path/to/blurred_face.jpg
```

## Live Camera Enhancement

Use the trained blur model on your webcam:

```powershell
python app.py live
```

The live mode enhances each camera frame with contrast correction, sharpening, and light denoising before prediction. Press `q` in the camera window to stop.

For better accuracy, live mode also detects the largest face and sends that face crop to the model instead of the full webcam frame.

Useful options:

```powershell
python app.py live --camera 1
python app.py live --no-enhance
python app.py live --no-face-detect
python app.py live --prediction-interval 1
```

Press `q` in the camera window to stop live mode. If the terminal is stuck, press `Ctrl + C`.
