# Artificial Neural Networks and Deep Learning

**Politecnico di Milano · Academic year 2024–2025 · Team LOS PINGUINOS**

Daniele Vozza, Francesco Tomasi, Zeno Peracchione and Lorenzo Galatea

Two computer vision assignments in Python, TensorFlow and Keras. In the first, the network predicts one label for an entire blood cell image. In the second, it labels each pixel of a Martian landscape.

| Assignment | Recorded result | Materials |
| --- | --- | --- |
| Blood cell classification | 98.24% local test accuracy in a saved notebook run | [Report](reports/classification.pdf) · [Archived run](classification/ConvNextSmall.ipynb) · [Revised notebook](classification/classification.ipynb) |
| Mars terrain semantic segmentation | 0.687 on the Kaggle leaderboard, as reported by the team | [Report](reports/segmentation.pdf) · [Focal U-Net](segmentation/segmentation.ipynb) · [Dilated U-Net](segmentation/058.ipynb) |

## 1 · Blood cell classification

We trained a classifier for eight types of blood cells in 96 × 96 RGB images. After comparing CNN baselines, we used a ConvNeXtSmall backbone pretrained on ImageNet, a dense classification head, augmentation, dropout and convolutional fine-tuning. Lorenzo compared optimizers to study convergence.

### How we selected the archived run

| Notebook | Highest saved validation accuracy | Saved local test result |
| --- | ---: | --- |
| Basic_model | 95.44% | No comparable test output |
| Basic_with_class_imbalance | 89.92% | No comparable test output |
| ConvNextSmall | 98.22% | **98.24%** on 2,392 images |
| ConvNextSmallFinal | **98.59%** | Evaluation failed after reloading a Lambda layer |

The archive preserves the training cells, test output and confusion matrix of the strongest completed local test we could trace. We removed Colab setup, intermediate logs and submission packaging. We identified a duplicate of ConvNextSmall by comparing file hashes.

The report lists 97.66% in the model discussion and 98.6% in the conclusion. Neither figure could be matched to a successful final test cell in the inspected notebooks. The report also describes failed Codabench submissions. Local results measure performance on the team's split.

The revised notebook stratifies using integer labels directly. The original argmax on a single label column returned zero for every sample. The revision also enables the backbone before choosing convolutional layers, recompiles for fine-tuning and uses serializable Keras layers. It follows the completed run's fixed augmentation pipeline. These changes require a fresh evaluation.

The [inference wrapper](classification/model.py) belongs to this task. It now loads the revised notebook's local `blood_cells.keras` checkpoint and returns one class ID per RGB image. The original wrapper referenced a Google Drive file named `weights.keras`. Its contents could not be identified from the wrapper alone.

## 2 · Mars terrain semantic segmentation

We assigned one of five labels to each pixel in 64 × 128 grayscale images of Mars. The labels were background, soil, bedrock, sand and big rock. Lorenzo inspected the training set and removed outliers.

The team's [report](reports/segmentation.pdf) records four Kaggle scores of 0.446, 0.496, 0.615 and **0.687**. None of the seven recovered notebooks links a Kaggle result to a submission. The final model described in the report combines three levels, dilated convolutions, squeeze-and-excitation, dropout of 0.2, L2 regularization and pixel weights of [0, 1, 1, 1, 2]. No recovered run matches all of these details.

### Which notebook should I open?

- **[Focal U-Net](segmentation/segmentation.ipynb)** uses the architecture from `Copiato.ipynb`. This run has the highest logged validation mean intersection over union (mIoU). The original reloaded model scored **0.6038 mIoU on 100 local test images**. It scored 0 IoU for the rare big rock class on that split.
- **[Dilated U-Net](segmentation/058.ipynb)** preserves the three-level architecture, dilation rates of 1, 2 and 4 and channel attention from `058.ipynb`. It is the closest architectural match to the report. It lacks dropout, L2 regularization and the additional weight for big rocks.

### Evidence from saved training logs

| Source notebook | Peak validation mIoU | First epoch at peak | Observation |
| --- | ---: | ---: | --- |
| Copiato | **0.6387** | 77 | Focal loss, 300 validation images. An exploratory plotting cell raised an index error. |
| 058 | 0.6305 | 69 | Three levels, 501 validation images. Model reload and prediction completed. |
| 0.595 | 0.6064 | 50 | Four levels with dropout. |
| 0.614 | 0.6063 | 52 | Four levels. CSV export cell has no recorded execution. |
| Frency05_2 | 0.4963 | 36 | Two levels with a dilated bottleneck. |
| Frenci03AUGMENTED | 0.4618 | 333 | A custom metric caused an error on reload. |
| 0612prima | 0.4610 | 55 | Earlier U-Net baseline. |

[Per-epoch validation logs](segmentation/validation.csv) were extracted from saved outputs. The runs used different data splits, cleaning rules and metric implementations. These peaks are historical observations, so they cannot establish which submission scored highest on Kaggle.

### Changes for reproducibility

Both notebooks use the original model-building functions. The revised pipeline normalizes each image once, flips images and masks together, and restores the weights with the best validation mIoU. The original focal run selected weights by pixel accuracy, while the dilated run used validation loss. The revisions omit Colab setup and exploratory plots.

With the original course data, the focal run filters repeated copies of the outlier mask at index 79. The dilated run removes 111 indices identified by the team. Each revision holds out 100 local test images and 300 validation images. The original dilated run had no labeled local test split. Re-evaluate the revised models before reporting new results.

## Run the notebooks

Use Python 3.12 in a virtual environment. From the repository root, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyter lab
```

Open the revised notebook for the selected task. Run from its own directory with the corresponding course data.

- **Classification** — Supply `classification/training_set_trimmed.npz` with `images` shaped (N, 96, 96, 3) in [0, 255] and `labels` containing IDs 0–7. The team kept the first 11,959 images in the original course ordering. The first run downloads ImageNet weights.
- **Segmentation** — Put the original `mars_for_students.npz` in `segmentation/` in its original ordering (2,615 training pairs). Alternatively, supply a cleaned `mars.npz` with `images` in [0, 255] and `masks` containing IDs 0–4, each shaped (N, 64, 128) with an optional singleton channel. The original file takes priority. Keep [mars_data.py](segmentation/mars_data.py) beside the notebooks. To export predictions for an unlabeled `test_set`, enable `write_csv` in the last cell.

Datasets and trained weights are excluded. The reports retain the team credits. Student numbers and account handles have been removed.

### Verification

```bash
python smoke.py classification
python smoke.py segmentation
python smoke.py segmentation --variant dilated
```

These CPU checks use synthetic inputs for one epoch per stage, save and reload the model, and verify predictions. The classification check uses random initialization and tests the inference wrapper. Both segmentation checks verify the parameter counts against the original model summaries and check the Kaggle CSV layout. Reproducing the historical scores requires the original data and experiment settings.
