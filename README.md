# helmet-classification-trained-cnn
Computer vision model that classifies workplace images as "With Helmet" or "Without Helmet" to automate safety compliance monitoring on construction sites and industrial plants for SafeGuard Corp.
HelmNet — Safety Helmet Detection for SafeGuard Corp

Workplace safety in hazardous environments like construction sites, factories, and industrial plants depends heavily on consistent helmet usage. Manual monitoring is slow, error-prone, and impractical at scale. SafeGuard Corp set out to build an automated image-analysis system that can flag helmet non-compliance in real time, reducing the risk of head injuries and improving operational efficiency.

This project develops and benchmarks multiple deep learning image classifiers to determine whether a worker in an image is With Helmet or Without Helmet, using a dataset of 4,125 real-world workplace images.

Key objectives

Build an accurate binary image classifier for helmet compliance
Compare custom CNN architectures against pretrained VGG-16 transfer learning variants
Address class imbalance (3,161 With Helmet vs. 964 Without Helmet)
Recommend the best-performing model for deployment in safety monitoring workflows
Dataset

4,125 RGB images (200×200, resized to 224×224 for modeling)
With Helmet: 3,161 images
Without Helmet: 964 images
Diverse conditions: lighting, angles, worker postures, construction sites, factories, and industrial settings
Workers depicted in varied activities — standing, using tools, moving
Approach

Exploratory Data Analysis — class distribution, pixel intensity distributions (overall + per RGB channel), and image quality inspection
Preprocessing — BGR→RGB conversion, resizing to 224×224, normalization (pixel/255), stratified 80/10/10 train/val/test split
Built and trained four progressively advanced models:
CNN from Scratch — 4 conv blocks with BatchNorm + MaxPooling, dense head with Dropout
VGG-16 (Base) — frozen pretrained ImageNet conv layers + lightweight classifier head
VGG-16 (Base + FFNN) — deeper fully connected head (512 → 256 → 128) with Dropout
VGG-16 (Base + FFNN + Data Augmentation) — added rotation, shifts, zoom, and horizontal flips
Evaluation using Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and training/validation curves
Comparative analysis across all four models to select the final candidate
Final result The CNN from Scratch model emerged as the best performer:

Accuracy: ~0.94
Recall: ~0.97
Precision: ~0.94
F1 Score: ~0.96
It demonstrated the strongest generalization with minimal overfitting, outperforming all VGG-16 transfer learning variants on this dataset. The VGG-16 + FFNN + Augmentation model is recommended as a strong alternative when precision and robustness are prioritized over raw recall.

Deliverables: Cleaned and preprocessed image dataset, trained CNN and VGG-16 model variants, evaluation reports, confusion matrices, training curves, comparative analysis, and final model recommendation for SafeGuard Corp's automated safety monitoring system.

Tech Stack (detailed)
Programming Language

Python 3
Deep Learning & Modeling

TensorFlow 2.19.0
Keras (Sequential and Functional APIs)
Layers: Conv2D, MaxPooling2D, BatchNormalization, Flatten, Dense, Dropout
Optimizers: Adam, SGD
Loss: Binary Crossentropy
Transfer Learning: VGG-16 pretrained on ImageNet (tensorflow.keras.applications.VGG16)
Computer Vision & Image Processing

OpenCV (opencv-python 4.12.0.88) — image resizing, color space conversion (BGR↔RGB), Gaussian blur inspection
ImageDataGenerator — data augmentation (rotation, width/height shift, zoom, horizontal flip)
Machine Learning & Evaluation

Scikit-learn 1.6.1
train_test_split with stratification
confusion_matrix, classification_report
accuracy_score, precision_score, recall_score, f1_score
Data Manipulation & Analysis

NumPy 2.0.2 — array operations and image tensor handling
Pandas 2.2.2 — label management and metrics tabulation
Data Visualization

Matplotlib 3.10.0 — training/validation curves, sample image plots, pixel intensity histograms
Seaborn 0.13.2 — confusion matrix heatmaps
Development Environment

Jupyter Notebook
Google Colab with T4 GPU runtime
Google Drive integration for dataset storage (images.npy, labels.csv)
Techniques Applied

Stratified train/validation/test split (80/10/10) to preserve class imbalance
Pixel normalization (min-max scaling)
Image resizing (200×200 → 224×224) for compatibility with pretrained networks
CNN architecture design with Batch Normalization and Dropout regularization
Transfer Learning with frozen VGG-16 ImageNet weights
Feature extraction + custom classifier head design (FFNN)
Data augmentation to combat overfitting and class imbalance
Reusable evaluation utilities (metrics table, confusion matrix plot, training-curve visualization)
Reproducibility via fixed random seeds (Python, NumPy, TensorFlow) and deterministic GPU ops

Quick Mentions:
Python · TensorFlow/Keras · VGG-16 Transfer Learning · OpenCV · Scikit-learn · NumPy · Pandas · Matplotlib · Seaborn · Jupyter Notebook · Google Colab (T4 GPU)
