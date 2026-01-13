# TMC-ML-Prediction-Framework

This repository contains the source code, dataset, and software demonstration for the manuscript:
**"Computational Modeling and Interpretability Analysis of Manufacturing Parameters in Titanium Matrix Composites"**

## 📂 Repository Structure

### 1. Core Data & Modeling
* `data.xlsx`: The **Training/Development Dataset (n=70)**, collected from literature and experimental records.
* `new_data.xlsx`: The **Independent External Validation Set (n=16)**, used strictly for testing model generalizability.
* `main.py`: The complete Python script for data preprocessing, ML modeling (Gradient Boosting, XGBoost, etc.), benchmarking, and automatic model selection.

### 2. Visualization & Interpretability (Reproducing Figures)
* `visualization_analysis.py`: Generates the **Feature Importance & Radar Chart** summary (corresponding to Figure X in the manuscript). It unifies feature contributions across multiple targets.
* `ice_visualization.py`: Generates **Individual Conditional Expectation (ICE) plots** with publication-quality styling, analyzing the non-linear effects of key manufacturing parameters.

### 3. Software Application
* `TMC_Property_Predictor_GUI.py`: A **Graphical User Interface (GUI)** demonstration of the prediction system.
    * *Note: This is a **Demo Version** intended for peer review. The core model weights are currently withheld pending Software Copyright Registration.*

## 🛡️ Data Privacy & Validation Strategy
To adhere to FAIR data principles while protecting ongoing proprietary research, the provided dataset has been processed as follows:

1.  **Label Anonymization**: Specific chemical identifiers for proprietary reinforcement phases have been replaced with morphological descriptors (e.g., `Reinforcement_Type_A` or general categories like `Particles/Whiskers`). This does not affect the mathematical integrity of the model.
2.  **Diversity-Oriented Validation**: The 16-sample independent test set (`new_data.xlsx`) was strategically selected to cover the full spectrum of the parameter space, including diverse reinforcement morphologies and critical processing variations (SPS vs. Hot Rolling). This ensures rigorous assessment of model robustness.

## 🚀 How to Run

### Prerequisites
Ensure Python 3.8+ is installed. Install the required dependencies:
```bash
pip install pandas numpy scikit-learn xgboost lightgbm openpyxl matplotlib seaborn
