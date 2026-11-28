# ♻️ AI Smart Waste Classification

**GitHub Topics:** `waste-classification` `machine-learning` `computer-vision` `extra-trees` `random-forest` `mobilenetv2` `transfer-learning` `recycling` `robotics` `scikit-learn` `pytorch` `python`

An image-based machine learning system that classifies waste into six categories: **Cardboard, Glass, Metal, Paper, Plastic, and Trash**.

This project represents the recognition stage of a planned robotic recycling system. The long-term vision is to identify waste materials, determine their appropriate disposal category, and eventually automate their segregation using a robotic mechanism.

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Project Objectives](#-project-objectives)
3. [Project Status](#-project-status)
4. [Waste Categories](#-waste-categories)
5. [Datasets](#-datasets)
6. [Technologies Used](#-technologies-used)
7. [Repository Structure](#-repository-structure)
8. [Project Workflow](#-project-workflow)
9. [Machine Learning Models](#-machine-learning-models)
10. [Results and Evaluation](#-results-and-evaluation)
11. [MobileNetV2 Deep Learning Benchmark](#-mobilenetv2-deep-learning-benchmark)
12. [Installation and Setup](#-installation-and-setup)
13. [How to Run](#-how-to-run)
14. [Saved Models and Results](#-saved-models-and-results)
15. [Limitations](#-limitations)
16. [Future Work](#-future-work)
17. [References](#-references)
18. [Team](#-team)
19. [Copyright and Usage Rights](#-copyright-and-usage-rights)

---

## 📖 Project Overview

Improper waste segregation is a significant environmental challenge. Different waste materials require different disposal and recycling processes, making accurate waste identification an important part of efficient waste management.

**AI Smart Waste Classification** explores the use of traditional Machine Learning and Deep Learning techniques to automatically identify waste materials from images.

The system classifies images into six categories and evaluates different approaches to determine their effectiveness.

The project investigates two primary approaches:

**1. Traditional Machine Learning**

Image features are extracted and supplied to multiple machine learning algorithms. Their performance is evaluated and compared to identify the best-performing traditional ML model.

**2. Deep Learning**

MobileNetV2 is implemented using transfer learning and fine-tuning to investigate deep learning-based image classification.

The recognition system is intended to serve as the foundation for a future automated waste segregation and robotic recycling system.

---

## 🎯 Project Objectives

- Develop an image-based waste classification system.
- Combine multiple publicly available waste image datasets.
- Perform image preprocessing and feature extraction.
- Train and evaluate multiple traditional machine learning algorithms.
- Compare models using training and testing performance.
- Identify the best-performing traditional ML model.
- Implement a MobileNetV2-based deep learning benchmark.
- Evaluate model performance on unseen and separately collected real-world images.
- Save trained models for future inference and experimentation.
- Establish a foundation for future robotic waste segregation.

---

## 🚧 Project Status

This project currently completes the **waste recognition stage only**.

The camera integration, decision-making layer, and robotic arm are planned for a future development phase. The complete robotic recycling system is not yet operational.

| Stage | Description | Status |
|---|---|---|
| 1. See | Camera captures waste on a conveyor | Planned |
| 2. Identify | Machine learning model classifies the material | **Completed** |
| 3. Decide | Map the predicted class to a recycling or general-waste stream | Planned |
| 4. Act | Robotic arm places the item into the appropriate bin | Planned |

The current results are based on offline model evaluation, including held-out dataset images and a separate collection of 30 real-world photographs.

---

## ♻️ Waste Categories

The system supports six waste categories:

| Category | Description |
|---|---|
| Cardboard | Cardboard boxes and packaging materials |
| Glass | Glass bottles, jars, and other glass objects |
| Metal | Metal cans and other metallic waste |
| Paper | Newspapers, paper sheets, and paper products |
| Plastic | Plastic bottles, containers, and packaging |
| Trash | General waste that does not belong to the other supported categories |

---

## 📂 Datasets

The project combines three publicly available waste image datasets.

### Dataset Distribution

| Dataset | Images Used | Description |
|---|---:|---|
| TrashNet | 2,527 | Waste images containing individual objects, generally against plain backgrounds |
| RealWaste | 3,905 | Real-world waste images collected in a landfill environment |
| TACO | 804 | Images of litter in real-world outdoor contexts |
| **Total** | **7,236** | **Combined dataset** |

### Dataset Preparation

- TrashNet provides images across the supported waste categories.
- RealWaste provides more realistic waste images from a landfill setting.
- Food Organics and Vegetation are excluded from the selected six-class classification task.
- TACO images are retained only when their annotated objects can be mapped consistently to a single supported waste category.
- Labels are harmonized before combining the datasets.

### Dataset Availability

The original datasets are not included in this GitHub repository.

They must be downloaded separately from their respective sources and arranged according to the paths expected by the dataset preparation notebooks.

Dataset licensing and usage conditions remain subject to the original dataset owners.

---

## 🛠️ Technologies Used

### Programming Language
- Python

### Data Processing and Analysis
- NumPy
- Pandas

### Image Processing
- OpenCV
- Scikit-image
- Pillow

### Data Visualization
- Matplotlib
- Seaborn

### Traditional Machine Learning
- Scikit-learn
- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Support Vector Machine
- Extra Trees Classifier

### Deep Learning
- PyTorch
- Torchvision
- MobileNetV2
- Transfer Learning
- Fine-tuning

### Development Tools
- Jupyter Notebook
- Git
- GitHub
- Git Large File Storage (Git LFS)

---

## 📁 Repository Structure

```text
AI-Smart-Waste-Classification/
│
├── app/
│
├── src/
│
├── results/
│
├── models/
│   ├── best_waste_classification_model.pkl
│   ├── extra_trees_color_texture_baseline.pkl
│   ├── extra_trees_hog_baseline.pkl
│   ├── final_best_traditional_ml_model.pkl
│   │
│   ├── mobilenetv2_waste_classifier.pth
│   ├── mobilenetv2_waste_classifier_finetuned.pth
│   │
│   ├── extra_trees_results.csv
│   ├── final_full_dataset_ml_comparison.csv
│   ├── initial_model_comparison.csv
│   └── model_comparison.csv
│
├── notebooks/
│   ├── 01_Dataset_Analysis.ipynb
│   ├── 02_Dataset_Analysis.ipynb
│   ├── 02_Dataset_Merging.ipynb
│   ├── 03_Feature_Extraction.ipynb
│   └── 04_Model_Training.ipynb
│
├── dataset/                 # Local datasets; not uploaded
│   ├── data/
│   └── test_real_world/
│
├── .gitattributes
├── .gitignore
└── README.md
```

**Note:**

- The `dataset/` directory represents the local dataset arrangement and is excluded from GitHub.
- Extracted `.npz` feature datasets are also excluded.
- Some directories may be empty or contain additional local files not tracked by Git.
- The notebooks use relative paths and should be executed from the `notebooks/` directory, subject to the path requirements in individual cells.

---

## ⚙️ Project Workflow

The project follows these stages:

### 1. Dataset Analysis

- Explore the available datasets.
- Inspect image dimensions and dataset distributions.
- Analyze the waste categories.
- Identify differences between image sources.

### 2. Dataset Merging

- Harmonize labels across the three datasets.
- Map source labels into six common waste categories.
- Combine the selected images into a unified dataset.
- Prepare the image index and corresponding labels.

### 3. Image Preprocessing and Feature Extraction

- Process images for traditional machine learning.
- Extract colour and texture information.
- Generate feature representations.
- Prepare the feature matrix and target labels.

The combined feature dataset contains:

| Property | Value |
|---|---:|
| Total samples | 7,236 |
| Extracted features per sample | 1,534 |
| Target classes | 6 |

HOG features are also explored as part of the feature extraction experiments.

### 4. Traditional ML Training

- Split the dataset into training and testing subsets.
- Train multiple classification algorithms.
- Evaluate training and testing accuracy.
- Compare the models.
- Select the best-performing traditional ML model.

### 5. Deep Learning Implementation

- Implement MobileNetV2.
- Apply transfer learning.
- Train and fine-tune the model.
- Evaluate validation performance.
- Save the model weights.

### 6. Real-World Evaluation

- Evaluate the MobileNetV2 benchmark on a separate collection of 30 real-world photographs.
- Analyze prediction performance.
- Identify challenges in generalizing from dataset images to real-world waste photographs.

The final Extra Trees model's real-world evaluation remains future work.

---

## 🤖 Machine Learning Models

Six traditional machine learning algorithms are investigated.

| Algorithm | Description |
|---|---|
| Logistic Regression | Linear classification baseline |
| K-Nearest Neighbors (KNN) | Distance-based classification |
| Decision Tree | Tree-based classification |
| Random Forest | Ensemble of decision trees |
| Support Vector Machine (SVM) | Classification using decision boundaries |
| Extra Trees Classifier | Ensemble learning using randomized decision trees |

### Selected Traditional ML Model: Extra Trees

The Extra Trees Classifier was selected as the final traditional ML model because it achieved the highest testing accuracy among the evaluated traditional ML candidates.

The selected implementation uses an ensemble of 500 decision trees and colour and texture features.

The saved model is:

`models/final_best_traditional_ml_model.pkl`

The model was selected using the held-out testing comparison. Its saved training state corresponds to the training partition; it has not been retrained on the entire labelled dataset.

---

## 📊 Results and Evaluation

### Traditional Machine Learning

The traditional ML experiment uses an 80:20 stratified train-test split.

The reported testing set contains 1,448 held-out images.

| Model | Role | Test Accuracy |
|---|---|---:|
| **Extra Trees** | **Final traditional ML model** | **66.78%** |
| Random Forest (tuned) | Comparison model | 65.26% |

Extra Trees achieved the highest testing accuracy among the evaluated traditional ML models and was selected as the final traditional ML model.

### Model Selection Considerations

Although Extra Trees achieved the highest testing accuracy, model performance should not be judged using accuracy alone.

A substantial difference between training and testing performance can indicate overfitting.

Further evaluation using precision, recall, F1-score, confusion matrices, and independent real-world testing is important before deployment.

### MobileNetV2 Results

MobileNetV2 was evaluated separately as a deep learning benchmark.

| Model | Evaluation Dataset | Accuracy |
|---|---|---:|
| MobileNetV2 (fine-tuned) | TrashNet validation set, 506 images | **90.12%** |
| MobileNetV2 (fine-tuned) | Separate real-world collection, 30 photographs | **60.00%** |

**Important:** The MobileNetV2 results and traditional ML results come from different experimental setups.

MobileNetV2 was trained and validated using TrashNet, whereas the traditional ML experiment uses the combined dataset. Therefore, their reported accuracy values should not be treated as a direct or controlled comparison.

The 60% real-world result belongs to the MobileNetV2 benchmark, not the final Extra Trees model.

---

## 🧠 MobileNetV2 Deep Learning Benchmark

MobileNetV2 is a lightweight convolutional neural network architecture designed for efficient image classification.

It is used in this project to explore transfer learning and fine-tuning for waste recognition.

### Implementation

The experiment includes:

- MobileNetV2 architecture.
- Transfer learning.
- Model training.
- Fine-tuning.
- Validation-based evaluation.
- Saving trained model weights.
- Testing on separately collected real-world photographs.

### Results

- Validation accuracy: **90.12%**
- Validation samples: **506**
- Real-world accuracy: **60.00%**
- Real-world photographs: **30**

### Evaluation Note

The difference between validation and real-world accuracy highlights the challenges of generalizing to images captured under different backgrounds, lighting conditions, object orientations, and environmental conditions.

MobileNetV2 is retained as a deep learning benchmark rather than being declared the final model of the project.

---

## 💻 Installation and Setup

### Prerequisites

Install the following:

- Python
- Git
- Git LFS
- Jupyter Notebook

### 1. Clone the Repository

Initialize Git LFS:

```bash
git lfs install
```

Clone the repository:

```bash
git clone https://github.com/mikhil-spec/AI-Smart-Waste-Classification.git
```

Navigate into the project:

```bash
cd AI-Smart-Waste-Classification
```

Git LFS is required to retrieve the large model files stored in GitHub LFS.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install numpy pandas scikit-learn scikit-image opencv-python pillow matplotlib seaborn joblib torch torchvision jupyter
```

A CPU-compatible PyTorch installation is sufficient for running the CPU-based experiments. For other configurations, follow the official PyTorch installation instructions.

### 4. Download the Datasets

The original datasets are not included in this repository.

Obtain them from their respective sources:

- TrashNet: https://github.com/garythung/trashnet
- RealWaste: Refer to the RealWaste research publication listed in the References section.
- TACO: https://tacodataset.org/

Arrange the datasets according to the directory paths referenced in:

`02_Dataset_Merging.ipynb`

The separate real-world photographs should be arranged according to the paths referenced in the real-world evaluation section of the training notebook.

### 5. Check File Paths

Some notebooks may contain absolute paths from the original development environment.

Before running them, inspect the dataset-loading cells and update any machine-specific paths to match your local directory structure.

---

## ▶️ How to Run

Start Jupyter Notebook from the project root:

```bash
jupyter notebook
```

Open the `notebooks/` directory and run the notebooks in the following order.

### Recommended Execution Order

| Order | Notebook | Purpose |
|---:|---|---|
| 1 | `01_Dataset_Analysis.ipynb` | Initial dataset exploration |
| 2 | `02_Dataset_Analysis.ipynb` | Analysis of all three datasets |
| 3 | `02_Dataset_Merging.ipynb` | Label harmonization and dataset merging |
| 4 | `03_Feature_Extraction.ipynb` | Colour, texture, and HOG feature extraction |
| 5 | `04_Model_Training.ipynb` | Traditional ML training, model comparison, MobileNetV2 benchmark, and evaluation |

The first two notebooks are exploratory and can be skipped if the required dataset preparation is already available.

### Execution Notes

- Ensure the original datasets are downloaded and placed correctly.
- Run the dataset merging notebook before feature extraction.
- Generate the required feature files before running the dependent traditional ML training cells.
- Ensure the required MobileNetV2 image dataset and real-world test images are available before running their respective sections.
- Use **Kernel → Restart & Run All** when reproducing an experiment from the beginning.
- Random seeds are set to 42 in the relevant experiments.

---

## 📦 Saved Models and Results

Trained models and experimental results are stored in the `models/` directory.

### Traditional ML Models

| File | Description |
|---|---|
| `final_best_traditional_ml_model.pkl` | Selected Extra Trees model |
| `best_waste_classification_model.pkl` | Saved waste classification model |
| `extra_trees_color_texture_baseline.pkl` | Extra Trees colour and texture baseline |
| `extra_trees_hog_baseline.pkl` | Extra Trees HOG baseline |

### Deep Learning Models

| File | Description |
|---|---|
| `mobilenetv2_waste_classifier.pth` | MobileNetV2 model weights |
| `mobilenetv2_waste_classifier_finetuned.pth` | Fine-tuned MobileNetV2 model weights |

### Experimental Results

| File | Description |
|---|---|
| `extra_trees_results.csv` | Extra Trees experimental results |
| `final_full_dataset_ml_comparison.csv` | Final traditional ML model comparison |
| `initial_model_comparison.csv` | Initial model comparison |
| `model_comparison.csv` | Model comparison results |

**Important:** Loading saved models may require the corresponding feature extraction pipeline, model architecture, class mapping, and preprocessing configuration.

For PyTorch models, recreate the corresponding MobileNetV2 architecture before loading the saved weights.

---

## ⚠️ Limitations

The project demonstrates the potential of machine learning for waste recognition, but several limitations remain.

1. **Generalization:** The final Extra Trees model has not yet been evaluated on the separate real-world photo collection.
2. **Overfitting:** A difference between training and testing performance may indicate that the traditional ML model does not generalize sufficiently well.
3. **Dataset Variation:** Different image sources contain variations in backgrounds, lighting, image quality, and object appearance.
4. **MobileNetV2 Evaluation:** The deep learning benchmark was trained on TrashNet alone and is not directly comparable with the traditional ML experiment.
5. **Limited Real-World Evaluation:** The MobileNetV2 real-world evaluation uses only 30 photographs.
6. **Unsupported Categories:** Food Organics and Vegetation are excluded from the six-class classification system.
7. **Training Data:** The final Extra Trees model has not yet been retrained on the complete labelled dataset.
8. **Robotic Integration:** Camera integration, automated decision-making, and robotic actuation have not yet been implemented.

---

## 🚀 Future Work

The following improvements are planned:

- Evaluate the final Extra Trees model on the separate real-world test photographs.
- Expand the real-world test dataset.
- Retrain the final traditional ML model using all appropriate labelled training data after final evaluation.
- Evaluate the already-extracted HOG features.
- Train MobileNetV2 on the combined dataset with appropriate data augmentation.
- Conduct a fair comparison using a common dataset split and evaluation procedure.
- Explore additional deep learning architectures.
- Improve generalization under varying lighting and background conditions.
- Add support for additional categories such as Food Organics.
- Explore object detection for scenes containing multiple waste objects.
- Integrate the recognition model with a camera.
- Develop a decision layer to determine the appropriate waste stream.
- Integrate a robotic arm for automated waste segregation.
- Evaluate inference speed and deployment performance on the target hardware.

---

## 📚 References

1. Thung, G., & Yang, M. (2016). *Classification of Trash for Recyclability Status.* CS229 Project Report, Stanford University.  
   https://github.com/garythung/trashnet

2. Single, S., Iranmanesh, S., & Raman, R. (2023). *RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning.* Information, MDPI.  
   https://doi.org/10.3390/info14020107

3. Proença, P. F., & Simões, P. (2020). *TACO: Trash Annotations in Context for Litter Detection.*  
   https://arxiv.org/abs/2003.06975

4. Sandler, M., et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition.

5. Breiman, L. (2001). *Random Forests.* Machine Learning, 45, 5–32.

6. Geurts, P., Ernst, D., & Wehenkel, L. (2006). *Extremely Randomized Trees.* Machine Learning, 63, 3–42.

7. Scikit-learn Documentation.  
   https://scikit-learn.org/

8. PyTorch Documentation.  
   https://pytorch.org/docs/

---

## 👥 Team

**Project Contributors:**

- **Mikhil Raj** — [@mikhil-spec](https://github.com/mikhil-spec)
- **Muskan Rana** — [@muskanrana100](https://github.com/muskanrana100)

---

## © Copyright and Usage Rights

**Copyright © 2026 Mikhil Raj and Muskan Rana. All Rights Reserved.**

This project, including its original source code, implementation, notebooks, documentation, custom workflows, trained model implementations, and other original contributions, is the intellectual property of its respective authors, subject to applicable third-party rights and licenses.

### 1. Ownership

- The authors retain ownership of their respective original contributions to this project.
- Public access to this repository does not transfer ownership or grant unrestricted usage rights.
- No individual or organization may falsely claim authorship or ownership of the original work.
- All rights not expressly granted are reserved.

### 2. Permitted Non-Commercial Use

Personal study, academic learning, and non-commercial educational reference are permitted with appropriate attribution.

Non-commercial sharing or modification is permitted subject to all of the following:

- Clearly crediting the original authors.
- Providing a link to the original GitHub repository.
- Identifying modifications and derivative work.
- Retaining the original copyright and attribution notices.
- Not presenting the original project or its contributions as independently created work.

### 3. Commercial Usage and Profit

Commercial use is not automatically permitted.

Prior written authorization from the authors is required before using this project, its original implementation, or its protected contributions in a commercial product, paid service, business, or revenue-generating activity.

Where commercial permission is granted, a separate written agreement must define:

- Commercial usage rights.
- Licensing fees, royalties, or mutually agreed revenue sharing.
- Payment and reporting arrangements.
- Attribution, recognition, and promotional credit.
- Ownership of modifications and derivative work.
- Duration and scope of authorization.

No profit-sharing percentage or commercial license is granted automatically through this README.

### 4. Attribution, Recognition, and Public Sharing

Where applicable to an authorized use, the authors request:

- Proper credit to Mikhil Raj and Muskan Rana.
- A reference or link to the original repository.
- Appropriate mentions and tags of the authors in public posts, publications, presentations, websites, and project announcements.
- Clear identification of the original work when it is incorporated into another project.
- Disclosure of significant modifications or derivative implementations.

### 5. Transparency, Access, and Oversight

For uses governed by a separate written agreement, the authors may require reasonable, relevant transparency regarding:

- Where and how the project is being used.
- Deployment and distribution of the authorized implementation.
- Relevant commercial activities and revenue reports.
- Attribution and public representation.
- Agreed verification or audit information.

Any access to deployment environments, project-related records, or operational information must be expressly agreed upon by the parties. This notice does not automatically grant access to private accounts, systems, confidential information, or unrelated business operations.

### 6. Unauthorized Usage

Unauthorized commercial exploitation, redistribution, misrepresentation, removal of copyright notices, or other infringement of protected rights may result in requests to stop the activity, remove infringing material, and other remedies available under applicable law.

The authors reserve their applicable legal rights and remedies.

### 7. Third-Party Materials

This copyright notice applies only to original materials owned by the project contributors.

The following remain subject to their respective owners' terms and licenses:

- TrashNet, RealWaste, and TACO datasets.
- PyTorch, Scikit-learn, OpenCV, and other software libraries.
- MobileNetV2 architecture and ImageNet-pretrained weights.
- Third-party research, publications, and other referenced materials.

Users are responsible for checking and complying with the applicable third-party terms.

### 8. Permission Requests

For academic collaboration, project reuse, modifications, redistribution, commercial licensing, or other permissions, contact the authors through their GitHub profiles:

- Muskan Rana: https://github.com/muskanrana100
- Mikhil Raj: https://github.com/mikhil-spec


**No commercial license or transfer of ownership is granted merely by accessing, viewing, or downloading this repository.**

---

**Thank you for visiting AI Smart Waste Classification! ♻️**

If you find this project useful, please acknowledge the original contributors and refer to the repository when discussing or sharing the work.
