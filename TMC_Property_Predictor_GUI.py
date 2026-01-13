"""
TMC Property Predictor GUI - Demo Version
=========================================

This is the graphical user interface (GUI) source code for the "Titanium Matrix Composites 
Property Prediction System".

NOTE: 
This is a PREVIEW/DEMO version intended for peer review and architectural demonstration.
The core machine learning model files (*.pkl) are currently withheld pending 
Software Copyright Registration (Software Copyright).

Functional Limitations:
- The GUI will launch and demonstrate the input fields and layout.
- The 'Predict' button runs in simulation mode (returns dummy values) because the 
  trained models are not loaded in this public repository.

Author: [Your Name/Lab Name]
License: Copyright (c) 2026. All Rights Reserved.
"""

import tkinter as tk
from tkinter import ttk, messagebox
from tkinter import filedialog
import pandas as pd
# import joblib  # Commented out for demo version
from tkinter import Toplevel, Text, Scrollbar, Button
# from ttkthemes import ThemedTk # Optional: Users might need to pip install ttkthemes

# ==============================================================================
# CONFIGURATION & MOCKUP
# ==============================================================================
# In the full version, models are loaded here:
# loaded_pipeline_Yield_strength = joblib.load('best_model_Yield_strength_MPa.pkl')
# loaded_pipeline_Tensile_strength = joblib.load('best_model_Tensile_strength_MPa.pkl')
# loaded_pipeline_Elongation = joblib.load('best_model_Elongation_%.pkl')

# Global variable to store results
prediction_results = None

# ==============================================================================
# CORE LOGIC
# ==============================================================================

def make_prediction():
    """
    Handles the prediction logic.
    In this DEMO version, it validates inputs but returns simulated results.
    """
    global prediction_results
    try:
        # 1. Capture User Inputs (This validates that the GUI works)
        content = float(entry_content.get())
        modulus = float(entry_modulus.get())
        reinforcement_type = reinforcement_type_var.get()
        size = float(entry_size.get())
        matrix_min = float(entry_matrix_min.get())
        matrix_max = float(entry_matrix_max.get())
        sintering_temp = float(entry_sintering_temp.get())
        sintering_time = float(entry_sintering_time.get())
        sintering_pressure = float(entry_sintering_pressure.get())
        hot_rolling = hot_rolling_var.get()
        hot_treatment = hot_treatment_var.get()

        # Handle conditional logic
        hot_rolling_temp = None
        hot_rolling_reduction = None
        if hot_rolling == 'Y':
            if entry_hot_rolling_temp.get():
                hot_rolling_temp = float(entry_hot_rolling_temp.get())
            if entry_hot_rolling_reduction.get():
                hot_rolling_reduction = float(entry_hot_rolling_reduction.get())

        hot_treatment_temp = None
        if hot_treatment == 'Y':
            if entry_hot_treatment_temp.get():
                hot_treatment_temp = float(entry_hot_treatment_temp.get())

        # 2. Construct Data Frame (Demonstrates data structure)
        new_data = pd.DataFrame({
            'Reinforcement_content (wt%)': [content],
            'Reinforcement_elastic_modulus (GPa)': [modulus],
            'Reinforcement_type (Particles, Whiskers or Flakes)': [reinforcement_type],
            'Reinforcement_size (nm)': [size],
            'Matrix_ minimum_size (μm)': [matrix_min],
            'Matrix_ maximum_size (μm)': [matrix_max],
            'Sintering_temperature (K)': [sintering_temp],
            'Sintering_time (min)': [sintering_time],
            'Sintering_pressure (MPa)': [sintering_pressure],
            'Hot_rolling (Yes or No)': [hot_rolling], 
            'Hot_rolling_temperature (K)': [hot_rolling_temp],
            'Hot_rolling_reduction (%)': [hot_rolling_reduction],
            'Hot_treatment (Yes or No)': [hot_treatment],  
            'Hot_treatment_temperature (K)': [hot_treatment_temp]
        })

        # 3. Prediction (SIMULATED FOR DEMO)
        # In full version: y_pred = model.predict(new_data)[0]
        import random
        y_pred_Yield_strength = 1050.0 + random.uniform(-10, 10) # Dummy value
        y_pred_Tensile_strength = 1120.0 + random.uniform(-10, 10)
        y_pred_Elongation = 5.5 + random.uniform(-0.5, 0.5)

        # 4. Display Results (Modified message for Demo)
        messagebox.showinfo(
            "Prediction Results (DEMO MODE)", 
            "NOTE: This is a demonstration run using simulated weights.\n"
            "Full model functionality is pending copyright registration.\n\n"
            f"Yield strength: {y_pred_Yield_strength:.2f} MPa (Simulated)\n"
            f"Tensile strength: {y_pred_Tensile_strength:.2f} MPa (Simulated)\n"
            f"Elongation: {y_pred_Elongation:.2f}% (Simulated)"
        )

        prediction_results = {
            'Yield_strength (MPa)': y_pred_Yield_strength,
            'Tensile_strength (MPa)': y_pred_Tensile_strength,
            'Elongation (%)': y_pred_Elongation,
            'Input data': new_data.iloc[0].to_dict()
        }

        if messagebox.askyesno("Save Results", "Would you like to save these results?"):
            save_results(prediction_results)

    except ValueError:
        messagebox.showerror("Input Error", "Please ensure all numeric fields contain valid numbers.")
    except Exception as e:
        messagebox.showerror("Error", str(e))

def batch_predict():
    """
    Simulates batch prediction logic.
    """
    global prediction_results
    messagebox.showinfo(
        "Batch Prediction", 
        "The batch prediction module requires the core model files (*.pkl).\n"
        "This feature is disabled in the public demo version."
    )

def save_batch_results(results):
    # Implementation hidden for demo
    pass

def preview_data(data):
    # Implementation same as full version
    pass

def save_to_csv(data, window):
    # Implementation same as full version
    pass

def save_results(results):
    try:
        file_path = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV Files', '*.csv')])
        if file_path:
            output_data = pd.DataFrame({
                **results['Input data'], 
                'Yield_strength (MPa)': [results['Yield_strength (MPa)']],
                'Tensile_strength (MPa)': [results['Tensile_strength (MPa)']],
                'Elongation (%)': [results['Elongation (%)']]
            })
            output_data.to_csv(file_path, index=False)
            messagebox.showinfo("Success", "Demo results saved successfully!")
    except Exception as e:
        messagebox.showerror("Error", str(e))

# ==============================================================================
# GUI LAYOUT LOGIC
# ==============================================================================

def update_hot_rolling_fields(*args):
    if hot_rolling_var.get() == 'N': 
        entry_hot_rolling_temp.grid_remove()
        label_hot_rolling_temp.grid_remove()
        entry_hot_rolling_reduction.grid_remove()
        label_hot_rolling_reduction.grid_remove()
    else:
        label_hot_rolling_temp.grid(row=2, column=0, padx=5, pady=5, sticky='E')
        entry_hot_rolling_temp.grid(row=2, column=1, padx=5, pady=5)
        label_hot_rolling_reduction.grid(row=3, column=0, padx=5, pady=5, sticky='E')
        entry_hot_rolling_reduction.grid(row=3, column=1, padx=5, pady=5)

def update_hot_treatment_fields(*args):
    if hot_treatment_var.get() == 'N': 
        entry_hot_treatment_temp.grid_remove()
        label_hot_treatment_temp.grid_remove()
    else:
        label_hot_treatment_temp.grid(row=2, column=0, padx=5, pady=5, sticky='E')
        entry_hot_treatment_temp.grid(row=2, column=1, padx=5, pady=5)

# Initialize Window
# Using standard tk to avoid external dependency issues for users
root = tk.Tk() 
# root = ThemedTk(theme="radiance") # Uncomment if you want to force ThemedTk
root.title("TMC Property Predictor (Demo Version)")

# Define fonts
default_font = ("Helvetica", 10)
style = ttk.Style()
style.configure('.', font=default_font)

# Main container
main_frame = ttk.Frame(root, padding="10 10 10 10")
main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

# Input Frame
input_frame = ttk.LabelFrame(main_frame, text="Input Parameters", padding="10 10 10 10")
input_frame.grid(row=0, column=0, sticky=(tk.W, tk.E))

# --- Row 0-8: Basic Parameters ---
labels = [
    "Reinforcement_content (wt%)", "Reinforcement_elastic_modulus (GPa)",
    "Reinforcement_type", "Reinforcement_size (nm)",
    "Matrix_minimum_size (μm)", "Matrix_maximum_size (μm)",
    "Sintering_temperature (K)", "Sintering_time (min)",
    "Sintering_pressure (MPa)"
]
entries = {}

# Helper to create inputs
for i, label_text in enumerate(labels):
    ttk.Label(input_frame, text=f"{label_text}:").grid(row=i, column=0, padx=5, pady=5, sticky='E')
    if "type" in label_text:
        reinforcement_type_var = tk.StringVar(value='Particles')
        ttk.OptionMenu(input_frame, reinforcement_type_var, 'Particles', 'Particles', 'Whiskers', 'Flakes').grid(row=i, column=1, padx=5, pady=5)
    else:
        entry = ttk.Entry(input_frame)
        entry.grid(row=i, column=1, padx=5, pady=5)
        entries[label_text] = entry

# Map entries to variable names for logic compatibility
entry_content = entries["Reinforcement_content (wt%)"]
entry_modulus = entries["Reinforcement_elastic_modulus (GPa)"]
entry_size = entries["Reinforcement_size (nm)"]
entry_matrix_min = entries["Matrix_minimum_size (μm)"]
entry_matrix_max = entries["Matrix_maximum_size (μm)"]
entry_sintering_temp = entries["Sintering_temperature (K)"]
entry_sintering_time = entries["Sintering_time (min)"]
entry_sintering_pressure = entries["Sintering_pressure (MPa)"]

# --- Hot Rolling Section ---
hot_rolling_frame = ttk.LabelFrame(main_frame, text="Hot rolling parameters", padding="10 10 10 10")
hot_rolling_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=10)

ttk.Label(hot_rolling_frame, text="Hot_rolling (Yes or No):").grid(row=0, column=0, padx=5, pady=5, sticky='E')
hot_rolling_var = tk.StringVar(value='N')
ttk.Radiobutton(hot_rolling_frame, text='Yes', variable=hot_rolling_var, value='Y').grid(row=0, column=1, padx=5, pady=5, sticky='W')
ttk.Radiobutton(hot_rolling_frame, text='No', variable=hot_rolling_var, value='N').grid(row=0, column=2, padx=5, pady=5, sticky='W')

label_hot_rolling_temp = ttk.Label(hot_rolling_frame, text="Hot_rolling_temperature (K):")
entry_hot_rolling_temp = ttk.Entry(hot_rolling_frame)
label_hot_rolling_reduction = ttk.Label(hot_rolling_frame, text="Hot_rolling_reduction (%):")
entry_hot_rolling_reduction = ttk.Entry(hot_rolling_frame)

hot_rolling_var.trace('w', update_hot_rolling_fields)

# --- Heat Treatment Section ---
hot_treatment_frame = ttk.LabelFrame(main_frame, text="Heat treatment parameters", padding="10 10 10 10")
hot_treatment_frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=10)

ttk.Label(hot_treatment_frame, text="Hot_treatment (Yes or No):").grid(row=0, column=0, padx=5, pady=5, sticky='E')
hot_treatment_var = tk.StringVar(value='N')
ttk.Radiobutton(hot_treatment_frame, text='Yes', variable=hot_treatment_var, value='Y').grid(row=0, column=1, padx=5, pady=5, sticky='W')
ttk.Radiobutton(hot_treatment_frame, text='No', variable=hot_treatment_var, value='N').grid(row=0, column=2, padx=5, pady=5, sticky='W')

label_hot_treatment_temp = ttk.Label(hot_treatment_frame, text="Hot_treatment_temperature (K):")
entry_hot_treatment_temp = ttk.Entry(hot_treatment_frame)

hot_treatment_var.trace('w', update_hot_treatment_fields)

# Initialize visibility state
update_hot_rolling_fields()
update_hot_treatment_fields()

# --- Buttons ---
predict_button = ttk.Button(main_frame, text="Predict (Demo)", command=make_prediction)
predict_button.grid(row=3, column=0, padx=5, pady=10)

button_batch_predict = ttk.Button(main_frame, text="Batch Prediction (Disabled)", command=batch_predict)
button_batch_predict.grid(row=4, column=0, padx=5, pady=10)

# Footer
ttk.Label(main_frame, text="Copyright © 2026. All Rights Reserved.", font=("Helvetica", 8)).grid(row=5, column=0, pady=20)

root.mainloop()
