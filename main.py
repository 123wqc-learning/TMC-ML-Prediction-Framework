import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score

# Suppress theoretical warnings for cleaner output during review
warnings.filterwarnings('ignore')

# =================================================================
# MODEL VALIDATION STRATEGY: Independent External Validation
# To ensure rigorous generalizability in materials design, 
# 'data.xlsx' (n=70) is used for training, while 'new_data.xlsx' (n=16) 
# serves as a completely unseen independent test set.
# =================================================================
# =================================================================
# VALIDATION STRATEGY: Diversity-Oriented Independent Testing
# The 16-sample test set was strategically selected to cover the 
# full spectrum of the parameter space, including:
# - Diverse reinforcement morphologies (Particles, Whiskers, Flakes)
# - Critical processing variations (SPS, Hot Rolling, Heat Treatment)
# This rigorous testing ensures model robustness across heterogeneous scenarios.
# =================================================================

print("Loading datasets and initializing informatics pipeline...")

# 1. Load Datasets
try:
    train_data = pd.read_excel('data.xlsx')
    new_data = pd.read_excel('new_data.xlsx')
except FileNotFoundError:
    print("Error: Please ensure 'data.xlsx' and 'new_data.xlsx' are in the same directory.")
    exit()

# 2. Data Preprocessing (Handling conditional dependencies)
def preprocess_data(df):
    df = df.copy()
    # Logic: If Hot Rolling/Treatment is 'N', explicitly set Temp/Reduction to NaN
    # This allows the imputer to handle them as 'missing/not applicable' rather than zeros
    df.loc[df['Hot_rolling (Yes or No)'] == 'N', ['Hot_rolling_temperature (K)', 'Hot_rolling_reduction (%)']] = np.nan
    df.loc[df['Hot_treatment (Yes or No)'] == 'N', ['Hot_treatment_temperature (K)']] = np.nan
    return df

train_data = preprocess_data(train_data)
new_data = preprocess_data(new_data)

# 3. Define Features and Targets
feature_columns = [
    'Reinforcement_content (wt%)', 'Reinforcement_elastic_modulus (GPa)', 
    'Reinforcement_type (Particles, Whiskers or Flakes)', 'Reinforcement_size (nm)', 
    'Matrix_ minimum_size (μm)', 'Matrix_ maximum_size (μm)', 
    'Sintering_temperature (K)', 'Sintering_time (min)', 'Sintering_pressure (MPa)', 
    'Hot_rolling (Yes or No)', 'Hot_rolling_temperature (K)', 
    'Hot_rolling_reduction (%)', 'Hot_treatment (Yes or No)', 
    'Hot_treatment_temperature (K)'
]

target_columns = ['Yield_strength (MPa)', 'Tensile_strength (MPa)', 'Elongation (%)']

X_train = train_data[feature_columns]
y_train = train_data[target_columns]
X_new = new_data[feature_columns]
y_true_new = new_data[target_columns]

# 4. Informatics Pipeline (Preprocessing & Encoding)
categorical_features = ['Reinforcement_type (Particles, Whiskers or Flakes)', 'Hot_rolling (Yes or No)', 'Hot_treatment (Yes or No)']
numerical_features = [col for col in feature_columns if col not in categorical_features]

preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')), 
        ('scaler', StandardScaler())
    ]), numerical_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
])

# 5. Candidate ML Regressors
models = {
    'Extra Trees': ExtraTreesRegressor(max_depth=10, min_samples_split=5, random_state=42),
    'Random Forest': RandomForestRegressor(max_depth=10, min_samples_split=5, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42),
    'XGBoost': XGBRegressor(max_depth=3, learning_rate=0.01, n_estimators=500, random_state=42, n_jobs=1),
    'SVR': SVR(),
    'MLP Regressor': MLPRegressor(alpha=0.01, max_iter=1000, random_state=42)
}

# 6. Evaluation and Benchmarking
evaluation_results = []

print("-" * 75)
print(f"{'Model':<18} | {'Target':<22} | {'Train R2':<10} | {'Test R2':<10}")
print("-" * 75)

for model_name, model in models.items():
    for target in target_columns:
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ])
        
        # Train on development set
        pipeline.fit(X_train, y_train[target])
        
        # Evaluate on training and independent unseen data
        y_pred_train = pipeline.predict(X_train)
        y_pred_test = pipeline.predict(X_new)
        
        r2_train = r2_score(y_train[target], y_pred_train)
        r2_test = r2_score(y_true_new[target], y_pred_test)
        mae_test = mean_absolute_error(y_true_new[target], y_pred_test)

        evaluation_results.append({
            'Model': model_name,
            'Target': target,
            'Train R2': r2_train,
            'Test R2 (Unseen)': r2_test,
            'Test MAE': mae_test
        })
        
        print(f"{model_name:<18} | {target:<22} | {r2_train:10.4f} | {r2_test:10.4f}")

# 7. Export Results to Excel for Documentation
evaluation_df = pd.DataFrame(evaluation_results)
try:
    evaluation_df.to_excel('model_performance_benchmarking.xlsx', index=False)
    print("-" * 75)
    print("Success: Results exported to 'model_performance_benchmarking.xlsx'")
except:
    print("Warning: Could not save Excel file. Please close the file if it is open.")

print("Task complete: All models evaluated via independent validation set.")
