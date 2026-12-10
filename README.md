# MaskNet: face mask detection that holds up on blurry, noisy images

A CNN that classifies faces as **`with_mask`** or **`without_mask`**, and stays accurate when the camera image is blurred, shaky or noisy. Most mask detectors are trained on clean photos and break on real webcam footage. This one trains on clean images **plus** blurred and noisy copies of them, and adds a real-time webcam mode with frame enhancement.

| Test accuracy | Precision | Recall |
|:---:|:---:|:---:|
| **97.02 %** | **96.99 %** | **97.14 %** |

<sub>Measured on the held-out test split of the merged clean + blurred dataset.</sub>

---

## How it works

```mermaid
flowchart LR
    A[Clean face images<br/>data/] --> B[create_blur_dataset.py<br/>Gaussian + motion blur + noise]
    B --> C[blur_dataset/]
    A --> D[merge_datasets.py]
    C --> D
    D --> E[merged_dataset/<br/>train · test]
    E --> F[app.py train<br/>CNN + class weights<br/>checkpoints · CSV · TensorBoard]
    F --> G[models/blur_mask_cnn.keras]
    G --> H[app.py predict<br/>single image]
    G --> I[app.py live<br/>webcam · face detection · enhancement]
```

### Robustness through augmentation

Every training image gets six degraded copies: three Gaussian-blur strengths and three motion-blur strengths, each with added Gaussian noise (σ = 15).

![Augmentations applied to each training image](docs/augmentation.jpg)

<sub>Generated with the functions in `create_blur_dataset.py` (kernels 5/11/17 and 7/15/25).</sub>

### Model

```mermaid
flowchart LR
    In[128×128×3] --> R[Rescale + random flip,<br/>rotation, zoom, contrast]
    R --> C1[Conv 32 → BN → Pool → Drop .2]
    C1 --> C2[Conv 64 → BN → Pool → Drop .2]
    C2 --> C3[Conv 128 → BN → Pool → Drop .2]
    C3 --> C4[Conv 256 → BN → GlobalAvgPool]
    C4 --> D1[Drop .45 → Dense 128 → Drop .3]
    D1 --> Out[Sigmoid: mask / no mask]
```

- Adam (lr 1e-3) with binary cross-entropy; tracks accuracy, precision and recall
- **Class weights** on by default, so a larger class can't dominate
- Early stopping (patience 4), a checkpoint every epoch, metrics saved to CSV and JSON, and optional TensorBoard

### Real-time webcam mode

`app.py live` finds the largest face (OpenCV Haar cascade), enhances the frame and predicts every *N* frames:

1. **CLAHE** contrast boost on the luminance channel
2. **Unsharp mask** to recover edges lost to blur
3. **Non-local-means denoising**

Adaptive preprocessing and checkpointing cut processing time in the webcam app by about **35 %**. You can also set how often it predicts with `--prediction-interval`.

---

## Quick start

```bash
pip install -r requirements.txt
```

**1. Put your images in this layout** (the dataset is not included in the repo):

```text
data/
  train/ with_mask/  without_mask/
  test/  with_mask/  without_mask/
```

**2. Build the blurred copies and merge them:**

```bash
python create_blur_dataset.py      # writes blur_dataset/
python merge_datasets.py --overwrite  # writes merged_dataset/
```

**3. Train:**

```bash
python app.py train                       # defaults: 15 epochs, batch 32, 128 px
python app.py train --epochs 25 --tensorboard
```

This saves `models/blur_mask_cnn.keras`, `models/labels.json`, per-epoch checkpoints in `models/checkpoints/`, and logs in `models/logs/`.

**4. Predict:**

```bash
python app.py predict path/to/face.jpg
python app.py live                        # webcam; press q to quit
python app.py live --no-enhance --prediction-interval 5
```

## Project structure

```text
app.py                  # train / predict / live (CNN, callbacks, webcam pipeline)
create_blur_dataset.py  # Gaussian + motion blur with noise for every image
merge_datasets.py       # combines clean and blurred data into merged_dataset/
requirements.txt
docs/augmentation.jpg
```

## Tech

Python · TensorFlow / Keras · OpenCV · NumPy

---

**Author:** [Vivek Kharnotia](https://vivekkharnotia.github.io) · M.Tech AI & ML, Lovely Professional University
