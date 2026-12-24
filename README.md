# Artificial Neural Networks and Deep Learning

**Politecnico di Milano · Academic year 2024–2025 · Team LOS PINGUINOS**

Daniele Vozza, Francesco Tomasi, Zeno Peracchione and Lorenzo Galatea developed these two computer vision projects in Python with TensorFlow and Keras.

## Homework 1 · Blood cell classification

The model takes a 96 × 96 RGB image of a blood cell and assigns it one of eight cell types. A ConvNeXtSmall backbone pretrained on ImageNet extracts features. Global average pooling and a dense classifier with dropout turn those features into class probabilities. Training starts with the backbone frozen, then fine-tunes its convolutional layers.

Francesco designed the data augmentation strategy, Daniele implemented the ConvNeXtSmall pipeline, Zeno selected layers for fine-tuning, and Lorenzo compared optimizers.

[Classification notebook](classification/classification.ipynb)

## Homework 2 · Semantic segmentation of Martian terrain

The model assigns each pixel in a 64 × 128 grayscale image to one of five classes: background, soil, bedrock, sand or big rock. The three-level U-Net uses skip connections to pass spatial detail from the encoder to the decoder. Dilated convolutions in the bottleneck capture context at different scales, and a squeeze-and-excitation block adjusts the weight of each feature channel.

Lorenzo explored the dataset and removed outliers, Francesco designed the architectures and bottleneck, Zeno developed the weighted loss, and Daniele tuned the hyperparameters.

[Segmentation notebook](segmentation/segmentation.ipynb)
