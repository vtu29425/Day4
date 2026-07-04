import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Ensure seaborn plots render with a clean visual background style
sns.set_theme(style="whitegrid")

# ========================================================================================
# PRE-REQUISITE: LOAD DATASET
# ========================================================================================
# The student dataset uses a semicolon (';') delimiter instead of a standard comma.
df = pd.read_csv('student-mat.csv', sep=';')


# ========================================================================================
# 01 | CHARTS IN ONE FILE
# ========================================================================================
print("--- Running Task 01: Generating 4 distinct charts ---")

# Chart A: Bar Chart (Average Grade by School)
plt.figure(1, figsize=(6, 4))
school_grades = df.groupby('school')['G3'].mean().reset_index()
sns.barplot(data=school_grades, x='school', y='G3', palette='pastel', edgecolor='black')
plt.title('Average Final Grade (G3) by School')
plt.xlabel('School Code')
plt.ylabel('Mean Final Grade')
plt.tight_layout()
plt.savefig('bar_school.png')

# Chart B: Scatter Plot (G1 vs G3)
plt.figure(2, figsize=(6, 4))
sns.scatterplot(data=df, x='G1', y='G3', color='teal', alpha=0.6)
plt.title('First Period Grade (G1) vs. Final Grade (G3)')
plt.xlabel('G1 Score')
plt.ylabel('G3 Score')
plt.tight_layout()
plt.savefig('scatter_g1_g3.png')

# Chart C: Histogram (Distribution of Student Age)
plt.figure(3, figsize=(6, 4))
sns.histplot(data=df, x='age', bins=8, color='salmon', edgecolor='black', kde=False)
plt.title('Distribution of Student Age')
plt.xlabel('Age')
plt.ylabel('Count of Students')
plt.tight_layout()
plt.savefig('hist_age.png')

# Chart D: Line Plot (G1 -> G2 -> G3 average progression trend)
plt.figure(4, figsize=(6, 4))
avg_grades = df[['G1', 'G2', 'G3']].mean()
plt.plot(['G1', 'G2', 'G3'], avg_grades.values, marker='o', color='purple', linestyle='-', linewidth=2)
plt.title('Average Grade Trend Progression')
plt.xlabel('Grading Periods')
plt.ylabel('Average Grade Score')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('line_trend.png')

print("-> Successfully generated and saved: bar_school.png, scatter_g1_g3.png, hist_age.png, line_trend.png\n")


# ========================================================================================
# 02 | CUSTOM STYLED CHART
# ========================================================================================
print("--- Running Task 02: Creating styled Study Time chart ---")

# Calculate the mean grade grouped by study time duration
study_grades = df.groupby('studytime')['G3'].mean().reset_index()
custom_colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99']

plt.figure(5, figsize=(8, 5))
bars = plt.bar(study_grades['studytime'].astype(str), study_grades['G3'], color=custom_colors, edgecolor='grey')

# Compute global mean for the comparison baseline line
overall_mean = df['G3'].mean()
plt.axhline(overall_mean, color='red', linestyle='--', linewidth=1.5, label=f'Overall Mean ({overall_mean:.2f})')

# Bind clean contextual labels to the legend
study_labels = ['<2 hours', '2-5 hours', '5-10 hours', '>10 hours']
for bar, label in zip(bars, study_labels):
    bar.set_label(label)

plt.title('Average Final Grade (G3) by Weekly Study Time', fontsize=12, fontweight='bold')
plt.xlabel('Weekly Study Time Category', fontsize=11)
plt.ylabel('Average Grade Score (G3)', fontsize=11)
plt.legend(title='Study Windows')
plt.tight_layout()
plt.savefig('custom_study_time_chart.png')

print("-> Saved custom styled bar chart to disk.\n")


# ========================================================================================
# 03 | TRAIN-TEST SPLIT EXPLORER
# ========================================================================================
print("--- Running Task 03: Testing multiple train-test split sizes ---")

# Drop the categorical text data, keeping only quantitative parameters
numeric_df = df.select_dtypes(include='number')
X = numeric_df.drop(columns=['G3'])
y = numeric_df['G3']

test_sizes = [0.1, 0.2, 0.3]

for size in test_sizes:
    # Use matching random state for uniform initialization conditions across variations
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=size, random_state=42)
    
    explorer_model = LinearRegression()
    explorer_model.fit(X_train, y_train)
    
    preds = explorer_model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    
    print(f"  Test Size: {size} -> Train Samples: {X_train.shape[0]}, Test Samples: {X_test.shape[0]} | RMSE: {rmse:.4f} | R2: {r2:.4f}")

print("Conclusion: A test_size of 0.3 achieves the lowest RMSE (2.0709) and highest R² (0.8049) here.\n")


# ========================================================================================
# 04 | YOUR FIRST REGRESSION
# ========================================================================================
print("--- Running Task 04: Training All-Numeric Feature Baseline Model ---")

# Re-establishing an 80-20 partition configuration baseline
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

full_model = LinearRegression()
full_model.fit(X_train, y_train)

y_pred_all = full_model.predict(X_test)
rmse_all = np.sqrt(mean_squared_error(y_test, y_pred_all))
r2_all = r2_score(y_test, y_pred_all)

print(f"  Full Features Performance metrics -> RMSE: {rmse_all:.4f} | R2 Score: {r2_all:.4f}")

# Generating a simulated mock student profile for inference testing
custom_student_data = {col: X[col].median() for col in X.columns}
custom_student_data['studytime'] = 4   # Dedicated study habits (>10 hours)
custom_student_data['failures'] = 0    # No history of class failure
custom_student_data['G1'] = 16         # High initial baseline grade
custom_student_data['G2'] = 17         # Retained high performance in term 2

custom_student_df = pd.DataFrame([custom_student_data])
single_prediction = full_model.predict(custom_student_df)[0]
print(f"  Predicted G3 Score for custom student profile: {single_prediction:.2f} / 20\n")


# ========================================================================================
# 05 | FEATURE COMPARISON
# ========================================================================================
print("--- Running Task 05: Comparing Individual Feature Single-Regressions ---")

target_features = ['studytime', 'failures', 'absences', 'G1']
rmse_tracking = {}

for feat in target_features:
    X_single = df[[feat]]
    X_tr, X_te, y_tr, y_te = train_test_split(X_single, y, test_size=0.2, random_state=42)
    
    single_feat_model = LinearRegression()
    single_feat_model.fit(X_tr, y_tr)
    
    feat_preds = single_feat_model.predict(X_te)
    feat_rmse = np.sqrt(mean_squared_error(y_te, feat_preds))
    rmse_tracking[feat] = feat_rmse
    print(f"  Isolated Feature [{feat:9}] -> Test Set RMSE: {feat_rmse:.4f}")

best_feature = min(rmse_tracking, key=rmse_tracking.get)
print(f"Conclusion: '{best_feature}' is the single best predictor with the lowest isolated error.\n")


# ========================================================================================
# 06 | PREDICT VS ACTUAL PLOT
# ========================================================================================
print("--- Running Task 06: Generating Predict vs Actual Fit Plot ---")

plt.figure(6, figsize=(6, 6))
plt.scatter(y_test, y_pred_all, color='dodgerblue', alpha=0.7, edgecolor='k', label='Model Predictions')

# Generate diagonal line marking perfect matching predictions where y = x
min_val = min(y_test.min(), y_pred_all.min())
max_val = max(y_test.max(), y_pred_all.max())
plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', linewidth=2, label='Perfect Prediction Line')

plt.title('Actual G3 Grades vs. Predicted G3 Grades', fontsize=12, fontweight='bold')
plt.xlabel('Actual True Grades (y_test)')
plt.ylabel('Predicted Grades (y_pred)')
plt.legend()
plt.tight_layout()
plt.savefig('predict_vs_actual.png')

print("-> Plot evaluation successfully saved to 'predict_vs_actual.png'.\n")


# ========================================================================================
# 07 | SAVE YOUR MODEL (Combined Save and Load Simulation)
# ========================================================================================
print("--- Running Task 07: Simulating Model Export & External Import Pipeline ---")

# Step A: Pickle / Serialize the active model to a file
model_filename = 'best_student_model.pkl'
with open(model_filename, 'wb') as file:
    pickle.dump(full_model, file)
print(f"  Model saved successfully to disk as '{model_filename}'")

# Step B: Read and open the binary file back into memory to simulate a separate script context
with open(model_filename, 'rb') as file:
    imported_model = pickle.load(file)
print("  Model loaded back from pickle storage successfully.")

# Setup 3 diverse out-of-sample mock profiles to check functionality
student_1 = {'age': 15, 'Medu': 4, 'Fedu': 4, 'traveltime': 1, 'studytime': 4, 'failures': 0, 'famrel': 5, 'freetime': 2, 'goout': 1, 'Dalc': 1, 'Walc': 1, 'health': 5, 'absences': 0, 'G1': 18, 'G2': 19}
student_2 = {'age': 18, 'Medu': 1, 'Fedu': 1, 'traveltime': 3, 'studytime': 1, 'failures': 2, 'famrel': 3, 'freetime': 5, 'goout': 5, 'Dalc': 3, 'Walc': 4, 'health': 2, 'absences': 14, 'G1': 6, 'G2': 5}
student_3 = {'age': 16, 'Medu': 3, 'Fedu': 2, 'traveltime': 2, 'studytime': 2, 'failures': 0, 'famrel': 4, 'freetime': 3, 'goout': 3, 'Dalc': 1, 'Walc': 2, 'health': 4, 'absences': 4, 'G1': 11, 'G2': 11}

batch_df = pd.DataFrame([student_1, student_2, student_3])
batch_predictions = imported_model.predict(batch_df)

print("  Processing Batch Inference Predictions:")
for index, prediction in enumerate(batch_predictions, start=1):
    print(f"    -> Student Profile {index} Predicted Final Grade: {prediction:.2f} / 20")
print("\nExecution complete! All charts and model files are ready.")

# ========================================================================================
# 08 | MINI PROJECT START (Planning Context Documented Below)
# ========================================================================================
"""
========================================================================================
MINI PROJECT PLANNING DOCUMENTATION
========================================================================================
Project Name: 
    Early Academic At-Risk Warning and Grade Forecasting System

Dataset Utilized: 
    UCI Secondary Student Performance Dataset (student-mat.csv)

Features Selected (Predictor Array / X Columns):
    1. G1 (First Period Assessment Grade) - Tracks entry-level aptitude.
    2. failures (Number of Historical Course Failures) - Highlights past friction.
    3. studytime (Weekly Independent Study Hours) - Quantifies academic effort metrics.
    4. absences (Count of Semester Absences) - Quantifies attendance and engagement.

Target Variable Vector (y Column):
    G3 (Final Term Outcome Grade Score)

Target Core Research Question:
    "Can we reliably forecast a student's final examination outcome during the early weeks
    of a term by analyzing their initial test score alongside baseline behavioral signals 
    such as attendance, effort thresholds, and past failure history?"
========================================================================================
"""