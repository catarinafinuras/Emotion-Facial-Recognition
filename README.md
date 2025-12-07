# Emotion Facial Recognition (Non-Deep Learning Pipeline)

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success)

> **Course:** 5ARE0 - Data Analysis and Learning Methods  
> **Academic Year:** 2025-2026  
> **Assignment:** Assignment 2  

## 📋 Table of Contents
- [Overview](#overview)
- [Dataset Description](#dataset-description)
- [Methodology](#methodology)
  - [Preprocessing & Augmentation](#preprocessing--augmentation)
  - [Feature Extraction](#feature-extraction)
  - [Models Evaluated](#models-evaluated)
- [Installation & Usage](#installation--usage)
- [Results](#results)
- [Live Demo](#live-demo)
- [Contributors](#contributors)
- [AI Usage Statement](#ai-usage-statement)

---

## 🔍 Overview
This project implements a **standard, non-deep-learning pipeline** for facial expression recognition on the **FER2013** dataset. 

Unlike modern CNN approaches, this project focuses on **classical machine learning** and **hand-crafted feature engineering**. We mapped pixel strings to images, extracted geometric and texture features, and evaluated four distinct classifiers: **SVM, Multilayer Perceptron (MLP), Random Forest, and a Fuzzy System**.

The goal was to achieve robust classification despite the dataset's severe class imbalance and low resolution (48x48), using strategies like class-aware weighting and fusion-based augmentation.

---

## 📊 Dataset Description
**Dataset:** FER2013 (Facial Expression Recognition 2013)  
**Input:** 48x48 pixel grayscale images.  
**Classes:** 7 Emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral).

### Data Splits
| Split | Role | Samples | Percentage |
| :--- | :--- | :--- | :--- |
| **Training** | Model Fitting | 28,709 | 80% |
| **PrivateTest** | Validation | 3,589 | 10% |
| **PublicTest** | Final Testing | 3,589 | 10% |

### Challenges
*   **Severe Imbalance:** "Happy" class (25%) vs "Disgust" class (1.5%). Ratio 16.5:1.
*   **Quality:** Low resolution, lighting variability, and occlusions (hands, glasses).

---

## ⚙️ Methodology

### Preprocessing & Augmentation
1.  **Normalization:** Pixel intensities scaled to `[0, 1]`.
2.  **Standardization:** Features centered to zero mean/unit variance using `StandardScaler` (fit on Train only).
3.  **Class-Aware Weighting:** Inverse frequency weighting applied to SVM/RF/MLP to penalize minority class errors.
4.  **Fusion-Based Augmentation Pipeline:**
    *   *Type A:* Horizontal Flipping (Pose variation).
    *   *Type B:* Quality (Contrast, Blur, Gaussian Noise).
    *   *Type C:* Spatial (Rotations ±15°, Translations, Scaling).
    *   *Type D:* Fusion (Probabilistic combination of A, B, C).

### Feature Extraction
We tested HOG, LBP, Regional Statistics, and Gradients. The best performance was achieved by **concatenating HOG and LBP**, resulting in **926 features**.

| Descriptor | Purpose |
| :--- | :--- |
| **HOG (Histogram of Oriented Gradients)** | Captures global edge orientations and facial geometry (eyebrows, mouth shape). |
| **LBP (Local Binary Patterns)** | Captures micro-textures (wrinkles, furrows) via circular neighborhood comparisons. |
| **Fusion** | **HOG + LBP** provided complementary shape + texture information. |

*Note: For SVM and Fuzzy systems, Mutual Information (MI) selection was used to reduce dimensionality due to computational costs.*

### Models Evaluated
1.  **Multilayer Perceptron (MLP):** *Best Performer.* 2 hidden layers (256, 128), ReLU, Adam optimizer. Used full 926 features.
2.  **Support Vector Machine (SVM):** RBF Kernel, C=1.0. Trained on top 50 MI-selected features due to quadratic scaling constraints.
3.  **Random Forest (RF):** 200 Trees, Max Depth 30. Showed significant overfitting despite ensemble averaging.
4.  **Fuzzy System (PyFUME):** One-vs-Rest Sugeno-TS architecture. Struggled with performance and speed.

---

## 💻 Installation & Usage

### Prerequisites
*   Python 3.12+
*   Jupyter Notebook

### Install Dependencies
```bash
pip install numpy pandas scikit-learn opencv-python matplotlib seaborn scipy pyfume
