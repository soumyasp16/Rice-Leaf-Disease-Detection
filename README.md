# Rice Leaf Disease Detection

## Project Overview

Rice is one of the most important food crops, and leaf diseases can affect crop health and production. This project uses computer vision and machine learning to classify rice leaf images into three disease categories:

- **Bacterial Leaf Blight**
- **Brown Spot**
- **Leaf Smut**

The notebook explores traditional machine learning, convolutional neural networks (CNNs), data augmentation, and transfer learning with MobileNetV2. The models are compared using test-set evaluation metrics, and MobileNetV2 achieved the strongest reported performance in this experiment.

> **Note:** This is an image-classification learning project. Its predictions should not be treated as a confirmed agricultural diagnosis. Results may vary on images captured in different field conditions.

## Objectives

- Explore and understand the rice leaf image dataset.
- Inspect image counts, formats, dimensions, and image validity.
- Preprocess images for machine learning and deep learning.
- Train and compare multiple classification models.
- Evaluate model performance using accuracy, precision, recall, F1-score, and confusion matrices.
- Use the selected transfer-learning model to predict the disease category of a new image.

## Dataset

The notebook reads images from a directory named `Data`. Each disease category should have its own subfolder.

Expected folder structure:

```text
RiceLeaf_Disease_Detection/
├── Data/
│   ├── Bacterial Leaf Blight/
│   ├── Brown Spot/
│   └── Leaf Smut/
├── RiceLeaf_Disease_Detection.ipynb
├── README.md
└── requirements.txt
```

The notebook reports **119 images** in the dataset. The dataset is described in the notebook as containing three disease categories. Make sure the folder names match the actual dataset folders because the notebook uses each image's parent-folder name as its class label.

### Dataset preparation

1. Download or obtain the rice leaf image dataset used for this project.
2. Create a `Data` folder in the project directory.
3. Place the images in separate disease-category subfolders.
4. Update `dataset_path` in the notebook's dataset-loading cell so it points to your local `Data` folder.

For example:

```python
from pathlib import Path

dataset_path = Path("Data")
```

The original notebook contains a machine-specific Windows path. Change it before running the notebook on another computer.

## Technologies and Libraries

- Python
- NumPy and Pandas
- Matplotlib and Seaborn
- OpenCV
- Pillow (PIL)
- Scikit-learn
- TensorFlow / Keras
- MobileNetV2
- Jupyter Notebook

## Project Workflow

### 1. Data collection and loading
Images are collected from the disease-category folders. The folder name is used as the label for each image.

### 2. Exploratory Data Analysis
The notebook examines:
- Number of images in each class
- Class distribution
- Sample images from each disease category
- Image dimensions and formats
- Missing records, duplicate image paths, and corrupted images

### 3. Image preprocessing
- Read images using OpenCV.
- Convert images from BGR to RGB.
- Resize images to **224 × 224** pixels.
- Normalize pixel values from the 0–255 range to the 0–1 range.
- Convert disease labels into numerical class indices.

### 4. Train, validation, and test split
The data is divided using stratified sampling:
- 70% training data
- 15% validation data
- 15% test data

The notebook uses a fixed random seed for reproducibility.

### 5. Model building
Five approaches are trained and compared:

1. **HOG + SVM** — extracts Histogram of Oriented Gradients (HOG) features and classifies them using a Support Vector Machine.
2. **Random Forest** — classifies the extracted HOG features using an ensemble of decision trees.
3. **CNN** — learns image features through convolutional and pooling layers.
4. **CNN with Data Augmentation** — applies random flipping, rotation, zoom, translation, and contrast changes during training.
5. **MobileNetV2 (Transfer Learning)** — uses an ImageNet-pretrained MobileNetV2 feature extractor with its base layers frozen and a custom classification head.

### 6. Model evaluation
The models are evaluated on the test set using:
- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Confusion matrices
- Classification reports

## Model Performance

The following results are recorded in the notebook's Model Comparison Report.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| HOG + SVM | 66.67% | 66.67% | 66.67% | 65.71% |
| Random Forest | 55.56% | 53.70% | 55.56% | 52.96% |
| CNN | 72.22% | 78.52% | 72.22% | 73.13% |
| CNN + Augmentation | 55.56% | 55.56% | 55.56% | 54.60% |
| **MobileNetV2** | **88.89%** | **91.67%** | **88.89%** | **88.57%** |

**Best-performing model in the recorded experiment:** MobileNetV2, with 88.89% test accuracy and a macro F1-score of 88.57%.

These are the results documented in the notebook. Re-running training may produce different values depending on the environment, dataset, and training conditions.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/soumyasp16/RiceLeaf_Disease_Detection.git
cd RiceLeaf_Disease_Detection
```



### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If you do not have a `requirements.txt` file yet, install the main libraries:

```bash
pip install numpy pandas matplotlib seaborn opencv-python pillow scikit-learn tensorflow jupyter
```

### 4. Start Jupyter Notebook

```bash
jupyter notebook
```

Open `RiceLeaf_Disease_Detection.ipynb`, check the dataset path, and run the cells in order.

## Predicting a New Rice Leaf Image

The notebook defines a prediction function named `predict_rice_disease`. After the MobileNetV2 model has been trained, run:

```python
predict_rice_disease("path/to/your/rice_leaf_image.jpg")
```

The function resizes the image, prepares it for the model, and displays the predicted class and confidence score.

## Saved Model Files

The notebook includes code to save the trained models and class labels:

```text
RiceLeaf_MobileNetV2.keras
RiceLeaf_SVM.pkl
RiceLeaf_RandomForest.pkl
class_names.json
```

These files are generated when the relevant save-model cells are executed. They are not created merely by cloning the repository. The MobileNetV2 model is used by the notebook's new-image prediction function.

## Challenges and Solutions

| Challenge | Approach used |
|---|---|
| Limited number of images | Explored data augmentation to increase training-image variety. |
| Different image dimensions | Resized images to 224 × 224 pixels. |
| Pixel-value differences | Normalized pixel values to the 0–1 range. |
| Risk of overfitting | Used dropout, validation data, and data augmentation experiments. |
| Similar visual symptoms | Compared CNN and transfer-learning approaches to learn visual patterns. |
| Training resource requirements | Experimented with MobileNetV2, a lightweight pretrained architecture. |
| Different model performance | Compared accuracy, macro precision, macro recall, macro F1-score, and confusion matrices. |

## Limitations and Future Improvements

- The dataset is small, so the reported test performance may not represent performance on all real-world rice leaf images.
- Images taken under different lighting, backgrounds, camera conditions, or field environments may affect predictions.
- More diverse and independently collected images should be added.
- Use cross-validation or a larger independent test set for more reliable evaluation.
- Consider fine-tuning selected MobileNetV2 layers and tuning hyperparameters.
- A future version could include a simple web application for uploading an image and viewing the prediction.

## Conclusion

This project demonstrates an end-to-end image-classification workflow for identifying three rice leaf disease categories. It covers exploratory data analysis, image preprocessing, traditional machine learning, CNN models, data augmentation, transfer learning, and model evaluation.

Among the five tested approaches, MobileNetV2 achieved the highest recorded test accuracy and macro F1-score. The experiment shows how transfer learning can be useful when working with a relatively small image dataset.

## Repository Contents

```text
RiceLeaf_Disease_Detection/
├── Data/                              # Dataset images (if included)
├── RiceLeaf_Disease_Detection.ipynb   # Main analysis and model notebook
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── RiceLeaf_MobileNetV2.keras         # Saved model (generated after training)
├── RiceLeaf_SVM.pkl                   # Saved SVM model (generated after training)
├── RiceLeaf_RandomForest.pkl          # Saved Random Forest model (generated after training)
└── class_names.json                   # Class labels (generated after training)
```

Only include the model files in the repository if you have generated them and intend to share them. Check dataset licensing and file sizes before uploading the dataset or trained model files to GitHub.
