# Deep Learning-Based Skin Lesion Classification Using ResNet50

## Overview

This project focuses on the classification of skin lesions using deep learning and transfer learning with **ResNet50**. The model is trained to classify dermoscopic images into seven different skin lesion categories using the HAM10000 dataset.

The main objective is to investigate how a pretrained ResNet50 model can be adapted to skin lesion classification through progressive fine-tuning while evaluating its performance on an imbalanced dataset.

The project uses a three-stage progressive fine-tuning approach, where deeper layers of ResNet50 are gradually unfrozen and trained to learn features specific to skin lesion images.

## Objectives

- Develop a deep learning model for multiclass skin lesion classification.
- Apply transfer learning using ImageNet-pretrained ResNet50.
- Implement progressive fine-tuning to adapt pretrained features to dermoscopic images.
- Investigate class imbalance and explore different handling strategies.
- Evaluate the model using accuracy, balanced accuracy, precision, recall and F1-score.

## Dataset

This project uses the **HAM10000 (Human Against Machine with 10,000 training images) dataset**.

The dataset contains 10,015 dermoscopic images belonging to seven different skin lesion categories.

**Dataset source:**  
[HAM10000 Dataset – Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T)

### Dataset Classes

| Class | Description |
|---|---|
| AKIEC | Actinic Keratoses and Intraepithelial Carcinoma |
| BCC | Basal Cell Carcinoma |
| BKL | Benign Keratosis-like Lesions |
| DF | Dermatofibroma |
| MEL | Melanoma |
| NV | Melanocytic Nevi |
| VASC | Vascular Lesions |

### Dataset Distribution

The dataset is naturally imbalanced, with Melanocytic Nevi (NV) representing the majority of images.

The original class distribution is:

| Class | Number of Images |
|---|---:|
| AKIEC | 326 |
| BCC | 513 |
| BKL | 1,097 |
| DF | 115 |
| MEL | 1,110 |
| NV | 6,712 |
| VASC | 141 |
| **Total** | **10,014** |

*Note: The class counts above are the previously calculated project counts. Verify them against the final metadata CSV before publication.*

### Dataset Splitting

A lesion-wise splitting strategy was used to prevent images belonging to the same lesion from appearing across different subsets.

| Dataset | Images |
|---|---:|
| Training | 6,007 |
| Validation | 1,002 |
| Testing | 3,006 |
| **Total** | **10,015** |

The test set was kept separate for final evaluation.

### Dataset Setup

The original image files are not included in this GitHub repository because of their size.

1. Download the HAM10000 dataset from the source linked above.
2. Extract the image archives.
3. Place the images and metadata in the dataset directory.
4. Update the dataset paths in the notebook according to your local or Google Colab environment.

The metadata and dataset split files can be included in the repository where permitted by the dataset terms.

## Methodology

The project follows these main steps:

1. Dataset collection and preprocessing.
2. Lesion-wise training, validation and testing split.
3. Image preprocessing and augmentation.
4. ResNet50 transfer learning.
5. Progressive fine-tuning.
6. Model evaluation and performance analysis.

### 1. Image Preprocessing

- Input image size: 224 × 224 pixels.
- Image channels: RGB.
- ResNet50 preprocessing function was applied to the input images.
- Training images were augmented using horizontal/vertical flipping, rotation, zoom, translation and contrast adjustments.

Augmentation was applied to training data to improve the model's ability to generalize.

### 2. Transfer Learning Using ResNet50

ResNet50 pretrained on ImageNet was used as the backbone architecture.

Instead of training the entire network from scratch, pretrained weights were used to extract useful image features. A classification head was added to predict the seven skin lesion categories.

### 3. Progressive Fine-Tuning

The model was trained in three stages.

**Stage 1 – Classification Head Training**

- The pretrained ResNet50 backbone was frozen.
- Only the newly added classification head was trained.
- This allowed the classifier to learn from the extracted features.

**Stage 2 – Fine-Tuning conv5**

- The deeper conv5 block was unfrozen.
- The classification head continued training.
- The deeper feature representations started adapting to skin lesion images.

**Stage 3 – Fine-Tuning conv4 and conv5**

- Both conv4 and conv5 blocks were unfrozen.
- The classification head continued training.
- More of the pretrained network was adapted to the target dataset.

Stage 3 was selected as the final model based on the experimental results.

## Experimental Exploration of Class Imbalance

Since HAM10000 contains an imbalanced class distribution, additional approaches were explored separately to investigate their effect on minority-class performance.

The experiments included:

- Baseline MLP using frozen ResNet50 features.
- SMOTE applied to extracted deep feature vectors.
- Class-balanced focal loss.
- Progressive fine-tuning of ResNet50.

These were separate experimental approaches. **SMOTE, focal loss and class weighting were not used in the final selected Stage 3 model.**

The final model used the original training distribution with image augmentation and progressive fine-tuning.

## Final Model Results

The selected Stage 3 model was evaluated on the untouched test set containing 3,006 images.

### Overall Performance

| Metric | Result |
|---|---:|
| Training Accuracy (Unaugmented) | 91.43% |
| Validation Accuracy | 79.34% |
| Test Accuracy | **80.04%** |
| Balanced Accuracy | 58.27% |
| Macro Precision | 62.56% |
| Macro Recall | 58.27% |
| Macro F1-Score | **59.94%** |
| Weighted F1-Score | 79.71% |

### Class-Wise Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| AKIEC | 0.6522 | 0.4592 | 0.5389 | 98 |
| BCC | 0.6581 | 0.4968 | 0.5662 | 155 |
| BKL | 0.6005 | 0.6970 | 0.6452 | 330 |
| DF | 0.3333 | 0.3529 | 0.3429 | 34 |
| MEL | 0.5639 | 0.5150 | 0.5383 | 334 |
| NV | 0.8964 | 0.9155 | 0.9059 | 2,013 |
| VASC | 0.6750 | 0.6429 | 0.6585 | 42 |

### Results and Observations

- The final model achieved 80.04% test accuracy.
- The NV class achieved the highest F1-score of 90.59%.
- Minority classes showed comparatively lower performance.
- The difference between accuracy and balanced accuracy highlights the impact of class imbalance.
- Macro F1 provides a better view of performance across all seven classes than accuracy alone.

## Project Architecture

The overall workflow is:

HAM10000 Dataset → Image Preprocessing → ResNet50 → Progressive Fine-Tuning → Seven-Class Classification → Performance Evaluation

The architecture diagram is available in the `architecture/` directory.

## Technologies Used

- Python
- TensorFlow
- Keras
- ResNet50
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab

## Repository Structure

```text
Skin-Lesion-Classification/
│
├── README.md
│
├── notebooks/
│   └── skin_lesion_classification.ipynb
│
├── dataset/
│   ├── HAM10000_metadata.csv
│   ├── train_split.csv
│   ├── val_split.csv
│   └── test_split.csv
│
├── architecture/
│   └── architecture.png
│
├── results/
│   ├── confusion_matrix.png
│   ├── classification_report.png
│   ├── training_accuracy.png
│   ├── training_loss.png
│   └── final_test_results.json
│
├── requirements.txt
│
└── .gitignore
```

*The file names above are suggested. Adjust them to match the files actually uploaded.*

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Skin-Lesion-Classification.git
```

### 2. Navigate to the Project

```bash
cd Skin-Lesion-Classification
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download HAM10000 from the official dataset source and extract the images and metadata.

### 5. Run the Notebook

Open the notebook using Jupyter Notebook or Google Colab.

Update the dataset paths and execute the notebook cells in order.

**Note:** Model training may require a GPU for faster execution. The notebook was developed using Google Colab.

## Limitations

- The dataset has a naturally imbalanced class distribution.
- Performance varies across the seven lesion categories.
- Minority classes require further improvement.
- The model is evaluated using the HAM10000 dataset and may not generalize to every clinical setting.

## Future Work

- Improve classification performance for minority classes.
- Investigate additional imbalance-handling techniques.
- Evaluate the model on independent external datasets.
- Develop a user-friendly interface for image-based predictions.
- Explore further model optimization and generalization techniques.

## Disclaimer

This project is developed for academic and research purposes. It is not intended to replace professional medical diagnosis or clinical evaluation.

## References

1. Tschandl, P., Rosendahl, C., and Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161. https://doi.org/10.1038/sdata.2018.161

2. He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep Residual Learning for Image Recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.

---

**Project:** Deep Learning-Based Skin Lesion Classification Using Transfer Learning  
**Backbone:** ResNet50  
**Selected Model:** Stage 3 – Progressive Fine-Tuning (conv4 + conv5)  
**Test Accuracy:** 80.04%
