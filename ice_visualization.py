"""
ICE Visualization Script for Materials Science Data
===================================================

This script generates Individual Conditional Expectation (ICE) plots 
with publication-quality styling suitable for scientific journals 
(e.g., Computational Materials Science).

Features:
- Automated NumPy compatibility patching.
- SCI/Publication-ready figure styling (Arial font, high DPI).
- Robust handling of missing values and categorical data.
- Batch processing for multiple targets and features.

Author: [Your Name/Lab Name]
Date: 2026-01-13
"""

import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.inspection import PartialDependenceDisplay

# Suppress minor warnings for cleaner output
warnings.filterwarnings('ignore')

# ==============================================================================
# CONFIGURATION
# ==============================================================================
DATA_FILE = 'data.xlsx'
OUTPUT_DIR = 'Figures_ICE_Plots'
MODEL_DIR = '.'  # Directory containing .pkl model files

# Features to analyze (Modify as needed)
FEATURES_TO_ANALYZE = [
    'Reinforcement_content (wt%)',
    'Sintering_pressure (MPa)',
    'Reinforcement_type (Particles, Whiskers or Flakes)', 
    'Hot_rolling_reduction (%)'
]

# Target variables (Must match model filenames)
TARGET_COLUMNS = [
    'Yield_strength (MPa)', 
    'Tensile_strength (MPa)', 
    'Elongation (%)'
]

# ==============================================================================
# 1. NUMPY COMPATIBILITY PATCH
# ==============================================================================
# Patch np.isnan to handle mixed types (str/float) safely during plotting
_original_isnan = np.isnan

def patched_isnan(x, *args, **kwargs):
    try:
        return _original_isnan(x, *args, **kwargs)
    except TypeError:
        # Treat non-numeric types (e.g., strings) as not-NaN for plotting purposes
        return np.zeros(np.shape(x), dtype=bool)

np.isnan = patched_isnan
# print("System: NumPy compatibility patch activated.")


# ==============================================================================
# 2. PLOTTING STYLE CONFIGURATION (Publication Ready)
# ==============================================================================
def set_publication_style():
    """Configures matplotlib for high-quality scientific figures."""
    sns.set_style("ticks")
    
    # Font settings: Arial is standard for scientific papers
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Helvetica']
    
    # Font sizes
    base_size = 12
    plt.rcParams['font.size'] = base_size
    plt.rcParams['axes.labelsize'] = base_size + 2
    plt.rcParams['xtick.labelsize'] = base_size
    plt.rcParams['ytick.labelsize'] = base_size
    plt.rcParams['legend.fontsize'] = base_size - 1

    # Lines and Ticks
    plt.rcParams['axes.linewidth'] = 1.5
    plt.rcParams['xtick.major.width'] = 1.5
    plt.rcParams['ytick.major.width'] = 1.5
    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'
    
    # Resolution
    plt.rcParams['figure.dpi'] = 150
    plt.rcParams['savefig.dpi'] = 600  # High DPI for print

set_publication_style()


# ==============================================================================
# 3. DATA LOADING & PREPROCESSING
# ==============================================================================
def load_and_preprocess(filepath):
    """Loads dataset and applies domain-specific cleaning rules."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
        
    print(f"Loading data from: {filepath}")
    df = pd.read_excel(filepath)
    
    # Handle conditional dependencies (Domain Knowledge)
    # Example: If no hot rolling, set related temp/reduction to NaN
    if 'Hot_rolling (Yes or No)' in df.columns:
        mask = df['Hot_rolling (Yes or No)'] == 'N'
        cols = ['Hot_rolling_temperature (K)', 'Hot_rolling_reduction (%)']
        df.loc[mask, [c for c in cols if c in df.columns]] = np.nan
        
    if 'Hot_treatment (Yes or No)' in df.columns:
        mask = df['Hot_treatment (Yes or No)'] == 'N'
        col = 'Hot_treatment_temperature (K)'
        if col in df.columns:
            df.loc[mask, col] = np.nan
            
    return df


# ==============================================================================
# 4. CORE PLOTTING FUNCTION
# ==============================================================================
def generate_ice_plots(target_name, feature_names, X, model_path, save_dir):
    """
    Generates PDP + ICE plots for a given target and list of features.
    
    Args:
        target_name (str): Name of the target variable.
        feature_names (list): List of feature names to plot.
        X (pd.DataFrame): The dataset (features only).
        model_path (str): Path to the saved .pkl model.
        save_dir (str): Directory to save output figures.
    """
    if not os.path.exists(model_path):
        print(f"  [Skip] Model not found: {model_path}")
        return

    print(f"  Analyzing target: {target_name}...")
    try:
        model = joblib.load(model_path)
    except Exception as e:
        print(f"  [Error] Failed to load model: {e}")
        return
    
    # Create a subdirectory for this target
    clean_target_name = target_name.replace(" ", "_").replace("(", "").replace(")", "")
    target_save_dir = os.path.join(save_dir, clean_target_name)
    os.makedirs(target_save_dir, exist_ok=True)
    
    for feature in feature_names:
        if feature not in X.columns:
            continue

        # Skip features with all NaN values
        if X[feature].isnull().all():
            continue
            
        print(f"    Plotting feature: {feature}")
        
        # Figure setup: 5x4 inches is good for single-column figures
        fig, ax = plt.subplots(figsize=(5, 4))
        
        try:
            # Generate ICE/PDP Plot
            PartialDependenceDisplay.from_estimator(
                estimator=model,
                X=X,
                features=[feature],
                kind='both',      # Show both individual (ICE) and average (PDP)
                subsample=50,     # Downsample for speed if dataset is huge
                n_jobs=1,         # Avoid parallelism issues with plotting backends
                grid_resolution=30,
                ax=ax,
                # Style: ICE lines (background, subtle)
                ice_lines_kw={"color": "gray", "alpha": 0.2, "linewidth": 0.8, "linestyle": "-"},
                # Style: PDP line (foreground, bold)
                pd_line_kw={"color": "#D62728", "linewidth": 2.5, "label": "Average (PDP)"} 
            )
            
            # --- Academic Styling ---
            ax.set_title('') # Keep empty for captioning in the manuscript
            ax.set_xlabel(feature, fontweight='normal')
            ax.set_ylabel(target_name, fontweight='normal')
            sns.despine() # Remove top and right borders
            
            # clean up legend
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                # Only show the PDP legend to avoid clutter
                ax.legend(handles=[handles[-1]], labels=['PDP'], loc='best', frameon=False)

            # Save formats: PDF (Vector) and PNG (High-Res Raster)
            safe_fname = f"{feature}_ICE".replace("/", "_").replace("\\", "_").replace(" ", "_")
            
            plt.savefig(os.path.join(target_save_dir, safe_fname + ".pdf"), bbox_inches='tight', format='pdf')
            plt.savefig(os.path.join(target_save_dir, safe_fname + ".png"), bbox_inches='tight', dpi=600)
            
            plt.close()
            
        except Exception as e:
            print(f"    [Error] Failed to plot {feature}: {e}")
            plt.close()

    print(f"  Finished {target_name}. Saved to: {target_save_dir}")


# ==============================================================================
# 5. MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    print("=== Starting ICE Visualization Analysis ===")
    
    # 1. Load Data
    try:
        df = load_and_preprocess(DATA_FILE)
    except Exception as e:
        print(f"Critical Error: {e}")
        exit()

    # 2. Prepare Output Directory
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    # 3. Iterate over targets and generate plots
    for target in TARGET_COLUMNS:
        # Construct model filename based on naming convention
        safe_target_name = target.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        model_filename = f'best_model_{safe_target_name}.pkl'
        
        generate_ice_plots(
            target_name=target,
            feature_names=FEATURES_TO_ANALYZE,
            X=df,
            model_path=model_filename,
            save_dir=OUTPUT_DIR
        )
        
    print("\n=== Analysis Complete ===")
    print(f"Figures saved in: {os.path.abspath(OUTPUT_DIR)}")
