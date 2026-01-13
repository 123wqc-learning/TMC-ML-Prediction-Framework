import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# =================================================================
# CONFIGURATION
# =================================================================
DATA_FILE = 'data.xlsx'
MODEL_DIR = '.'  # Directory where models are saved
TARGET_COLUMNS = ['Tensile_strength (MPa)']  # Can be a list of multiple targets
OUTPUT_FILE = 'shap_summary_plot.png'

# Feature Definitions (Must match the training phase)
FEATURE_COLUMNS = [
    'Reinforcement_content (wt%)', 'Reinforcement_elastic_modulus (GPa)', 
    'Reinforcement_type (Particles, Whiskers or Flakes)', 'Reinforcement_size (nm)', 
    'Matrix_ minimum_size (μm)', 'Matrix_ maximum_size (μm)', 
    'Sintering_temperature (K)', 'Sintering_time (min)', 'Sintering_pressure (MPa)', 
    'Hot_rolling (Yes or No)', 'Hot_rolling_temperature (K)', 
    'Hot_rolling_reduction (%)', 'Hot_treatment (Yes or No)', 
    'Hot_treatment_temperature (K)'
]

CATEGORICAL_FEATURES = [
    'Reinforcement_type (Particles, Whiskers or Flakes)', 
    'Hot_rolling (Yes or No)', 
    'Hot_treatment (Yes or No)'
]

# =================================================================
# PLOTTING STYLE (Publication Quality)
# =================================================================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
sns.set_style("ticks")  # "ticks" style is often cleaner for papers than "whitegrid"

# =================================================================
# MAIN EXECUTION
# =================================================================

def load_data_and_preprocess(filepath):
    """Loads data and rebuilds the preprocessing pipeline structure."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file '{filepath}' not found.")
        
    data = pd.read_excel(filepath)
    X = data[FEATURE_COLUMNS]
    
    numerical_features = [col for col in FEATURE_COLUMNS if col not in CATEGORICAL_FEATURES]

    # Reconstruct the preprocessing pipeline used in training
    # Note: Ideally, one should save/load the preprocessor object using joblib.
    # Here, we reconstruct it to ensure the SHAP explainer receives the correct format.
    preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ]), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL_FEATURES)
    ])
    
    # Fit and transform to get the feature names and matrix
    X_transformed = preprocessor.fit_transform(X)
    
    # Extract clean feature names for the plot
    raw_feature_names = preprocessor.get_feature_names_out()
    feature_names = [name.replace('num__', '').replace('cat__', '') for name in raw_feature_names]
    
    return X_transformed, feature_names

def load_model(target):
    """Loads the best saved model for a specific target."""
    # Format filename to match the saved pattern
    clean_target = target.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
    filename = os.path.join(MODEL_DIR, f'best_model_{clean_target}.pkl')
    
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Model file '{filename}' not found. Please run the training script first.")
        
    return joblib.load(filename)

def run_shap_analysis():
    print(f"Starting SHAP analysis on {DATA_FILE}...")
    
    # 1. Prepare Data
    X_transformed, feature_names = load_data_and_preprocess(DATA_FILE)
    
    # 2. Setup Plot
    n_targets = len(TARGET_COLUMNS)
    fig, axes = plt.subplots(nrows=1, ncols=n_targets, figsize=(10 * n_targets, 8))
    if n_targets == 1:
        axes = [axes] # Ensure axes is always a list/array
        
    # 3. Loop through targets
    for idx, target in enumerate(TARGET_COLUMNS):
        print(f"  > Analyzing target: {target}")
        
        try:
            full_pipeline = load_model(target)
            
            # Extract the actual regressor from the pipeline
            # Assuming the pipeline step is named 'model' as per training script
            if isinstance(full_pipeline, Pipeline):
                model = full_pipeline.named_steps['model']
            else:
                model = full_pipeline

            # 4. Compute SHAP Values
            # shap.Explainer is smarter than KernelExplainer; it auto-selects TreeExplainer for XGB/GB
            # which is much faster and accurate.
            explainer = shap.Explainer(model, X_transformed)
            shap_values = explainer(X_transformed)

            # 5. Plot
            plt.sca(axes[idx]) # Set current axis
            
            # Summary plot (Beeswarm is the modern default, 'dot' mimics the classic style)
            # We pass the matplotlib=True argument to capture it in our figure
            shap.summary_plot(
                shap_values, 
                X_transformed, 
                feature_names=feature_names,
                show=False,
                plot_type="dot",
                max_display=10 # Show top 10 features
            )
            
            axes[idx].set_title(f"SHAP Summary: {target}", fontsize=14, fontweight='bold', pad=20)
            
        except Exception as e:
            print(f"Error analyzing {target}: {str(e)}")

    # 6. Save and Show
    plt.tight_layout()
    plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches='tight')
    print(f"SHAP summary plot saved to {OUTPUT_FILE}")
    # plt.show() # Uncomment if running in Jupyter/IDE

if __name__ == "__main__":
    run_shap_analysis()