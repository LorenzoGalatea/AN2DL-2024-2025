# Artificial Neural Networks and Deep Learning

**Politecnico di Milano · Academic year 2024–2025 · Team LOS PINGUINOS**

Daniele Vozza, Francesco Tomasi, Zeno Peracchione and Lorenzo Galatea

Two computer vision assignments in Python, TensorFlow and Keras. In the first, the network predicts one label for an entire blood cell image. In the second, it labels each pixel of a Martian landscape.

| Assignment | Recorded result | Materials |
| --- | --- | --- |
| Blood cell classification | 98.24% local test accuracy in a saved notebook run | [Report](reports/classification.pdf) · [Archived run](classification/ConvNextSmall.ipynb) · [Revised notebook](classification/classification.ipynb) |
| Mars terrain semantic segmentation | 0.687 on the Kaggle leaderboard, as reported by the team | [Report](reports/segmentation.pdf) · [Reference reconstruction](segmentation/segmentation.ipynb) |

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

## 2 · Mars terrain semantic segmentation

We worked with 64 × 128 grayscale images and five mask labels (background, soil, bedrock, sand and big rock). Lorenzo explored the dataset and removed outliers. The report tracks four leaderboard scores, from 0.446 through 0.496 and 0.615 to **0.687**.

The accompanying notebook is a **new reconstruction from the report**. The original final notebook and weights are still needed to verify the competition submission. The reconstruction combines three U-Net levels, dilated convolutions, squeeze-and-excitation, dropout, L2 regularization and pixel weights of [0, 1, 1, 1, 2]. The notebook documents implementation choices and computes foreground mean IoU locally. The historical leaderboard result belongs to the team's original submission.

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
- **Segmentation** — Supply `segmentation/mars.npz` with cleaned `images` in [0, 255] and `masks` containing IDs 0–4. Each array has shape (N, 64, 128), optionally with a trailing singleton channel.

Datasets and trained weights are excluded. The reports retain the team credits. Student numbers and account handles have been removed.

### Verification

Run `python smoke.py classification` or `python smoke.py segmentation` for a CPU check with synthetic inputs. Each check runs one epoch per stage, saves and reloads the model, and checks prediction shapes. The classification check uses random initialization to avoid downloading weights. These checks cover execution only. Reproducing the reported scores requires the original datasets and experiment settings.
