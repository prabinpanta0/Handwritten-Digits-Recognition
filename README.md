# Handwritten Digits Recognition using convolutional neural networks (CNN)
This repository contains a project that implements a convolutional neural network (CNN) to recognize handwritten digits from the MNIST dataset. The model is trained to classify images of handwritten digits (0-9) with high accuracy.

<img src="images/image.png" alt="Handwritten Digits" width="auto">

## Neural Network
Neural networks are a series of algorithms that attempt to recognize underlying relationships in a set of data through a process that mimics the way the human brain operates. In this project, we use a convolutional neural network (CNN), which is particularly effective for image recognition tasks.

<div background-color: "#f0f0f0;">
<img src="images/neural_network.png" alt="Neural Network Illustration" width="auto">
</div>

## Convolutional Neural Networks (CNN)
CNNs are a class of deep neural networks that are particularly effective for analyzing visual imagery. They consist of multiple layers, including convolutional layers, pooling layers, and fully connected layers. The convolutional layers apply filters to the input image to extract features, while pooling layers reduce the spatial dimensions of the feature maps. Fully connected layers then use these features to classify the input image.
<div background-color: "#f0f0f0;">
<img src="images/cnn.png" alt="CNN Architecture" width="auto">
</div>

## Layers of CNN

1. **Convolutional Layer**: This layer applies a set of filters to the input image to create feature maps that highlight important features such as edges, textures, and patterns.
2. **Pooling Layer**: This layer reduces the spatial dimensions of the feature maps, which helps to decrease the computational load and prevent overfitting. Common pooling methods include max pooling and average pooling.
3. **Fully Connected Layer**: This layer connects every neuron in one layer to every neuron in the next layer. It is responsible for making the final classification based on the features extracted by the previous layers.

<img src="images/cnn_layers.png" alt="Fully Connected Layer Illustration" width="auto">

## How CNN Works
1. **Input Layer**: The input layer receives the raw pixel values of the handwritten digit images.
2. **Feature Extraction**: The convolutional and pooling layers work together to extract relevant features from the input images.
3. **Classification**: The fully connected layers use the extracted features to classify the images into one of the ten digit classes (0-9).

Image classification or object recognition is a problem is passing an image as a parameter and predicting whether a condition is satisfied or not (cat or not, dot or not), or the probability or most satisfying condition for an image. We are able to quickly recognize patterns, generalize from previous information and knowledge.

<img src="images/image_classification.png" alt="What we see vs what computer sees" width="auto">

```python
model = Sequential([
        Input(shape=input_shape),
        Conv2D(32, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
```

## Results
<img src="images/testacc_testloss.png" alt="Test Accuracy and Loss comparison bettwen models" width="auto">

```
Test set size: 14000

Model 1 (Single Split + Augmentation): Accuracy = 0.9933, Loss = 0.0218
Model 2 (K-Fold CV Best):              Accuracy = 0.9905, Loss = 0.0345
Model 3 (Self-Training):               Accuracy = 0.9924, Loss = 0.0334
```

<img src="images/bmodel_pred.png" alt="Best Model Prediction on Test Data" width="auto">

---

> No need to say anything more. This project definitely sucks...
>
> Just kill me already.

made by [@prabin]("https://github.com/prabinpanta0")
