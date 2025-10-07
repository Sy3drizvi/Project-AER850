
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib
from scipy.stats import randint

## STEP 1: PROCESSING THE DATA
df = pd.read_csv("Project_1_Data.csv")
print(df.info())

# SPLITTING THE DATA
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=775)
train_idx, test_idx = next(splitter.split(df, df["Step"]))
X_train = df.iloc[train_idx].drop("Step", axis=1)
y_train = df.iloc[train_idx]["Step"]
X_test = df.iloc[test_idx].drop("Step", axis=1)
y_test = df.iloc[test_idx]["Step"]

## STEP 2: DATA VISUALIZATION
# Histograms to display data
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0,0].hist(y_train, bins=13, color='blue'); axes[0,0].set_title('Step Values')
axes[0,1].hist(X_train['X'], bins=20, color='green'); axes[0,1].set_title('X Values')
axes[1,0].hist(X_train['Y'], bins=20, color='orange'); axes[1,0].set_title('Y Values')
axes[1,1].hist(X_train['Z'], bins=20, color='red'); axes[1,1].set_title('Z Values')
plt.tight_layout(); plt.show()

# 3D Scatter plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
scatter = ax.scatter(X_train['X'], X_train['Y'], X_train['Z'], c=y_train, cmap='viridis', s=50)
plt.colorbar(scatter); ax.set_title('3D Scatter Plot of Coordinates by Step')
plt.show()

## STEP 3: CORRELATION ANALYSIS
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap='coolwarm')
plt.title('Correlation Matrix'); plt.tight_layout(); plt.show()

## STEP 4: MODEL DEVELOPMENT

# Random Forest
rf = GridSearchCV(RandomForestClassifier(random_state=45), {
    'n_estimators': [150, 250, 350], 'max_depth': [15, 25, 35],
    'min_samples_split': [2, 5, 10], 'min_samples_leaf': [3, 4]
}, cv=5, scoring='accuracy').fit(X_train, y_train)

# SVM diagram
svm = GridSearchCV(SVC(), {
    'C': [0.01, 0.1, 1, 10, 100], 'gamma': [0.001, 0.01, 0.1, 1, 10],
    'kernel': ['linear', 'rbf', 'poly'], 'degree': [2, 3, 4], 'coef0': [0.0, 0.1, 0.5]
}, cv=5, scoring='accuracy').fit(X_train, y_train)

# Decision Tree
dt = RandomizedSearchCV(DecisionTreeClassifier(random_state=42), {
    'max_depth': randint(10, 50), 'min_samples_split': randint(2, 20),
    'min_samples_leaf': randint(1, 10), 'criterion': ['gini', 'entropy']
}, n_iter=100, cv=5, random_state=42, scoring='accuracy').fit(X_train, y_train)

# Gradient Boosting
gb = RandomizedSearchCV(GradientBoostingClassifier(), {
    'n_estimators': range(10, 50, 10), 'learning_rate': [0.1, 0.2, 0.3, 0.4, 0.5],
    'max_depth': range(2, 6), 'min_samples_split': range(3, 10, 2)
}, cv=5, n_jobs=-1).fit(X_train, y_train)

models = {'Random Forest': rf, 'SVM': svm, 'Decision Tree': dt, 'Gradient Boosting': gb}
for name, model in models.items():
    print(f"\n{name} Best Score: {model.best_score_:.4f}")

## STEP 5: MODEL EVALUATION
def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    print(f"\n{name} Performance:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, average='weighted'):.4f}")
    print(f"F1-Score: {f1_score(y_test, y_pred, average='weighted'):.4f}")
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {name}'); plt.show()
    return y_pred

for name, model in models.items():
    evaluate_model(name, model, X_test, y_test)

## STEP 6: STACKED MODELS
# Stacked Model 1 (with scaling)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

stack1 = StackingClassifier(
    estimators=[('rf', rf.best_estimator_), ('svm', svm.best_estimator_)],
    final_estimator=LogisticRegression(max_iter=1000)
).fit(X_train_scaled, y_train)

# Stacked Model 2 (without scaling)
stack2 = StackingClassifier(
    estimators=[('rf', rf.best_estimator_), ('dt', dt.best_estimator_)],
    final_estimator=LogisticRegression()
).fit(X_train, y_train)

# Evaluate stacked models
stack1_pred = stack1.predict(X_test_scaled)
stack2_pred = stack2.predict(X_test)

print(f"\nStacked RF&SVM Performance:")
print(f"Accuracy: {accuracy_score(y_test, stack1_pred):.4f}")
print(f"Precision: {precision_score(y_test, stack1_pred, average='weighted'):.4f}")
print(f"F1-Score: {f1_score(y_test, stack1_pred, average='weighted'):.4f}")

print(f"\nStacked RF&DT Performance:")
print(f"Accuracy: {accuracy_score(y_test, stack2_pred):.4f}")
print(f"Precision: {precision_score(y_test, stack2_pred, average='weighted'):.4f}")
print(f"F1-Score: {f1_score(y_test, stack2_pred, average='weighted'):.4f}")

# Confusion Matrix for Stacked Model 1 (RF & SVM)
plt.figure(figsize=(8, 6))
cm_stack1 = confusion_matrix(y_test, stack1_pred)
sns.heatmap(cm_stack1, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Stacked Model (RF & SVM)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Confusion Matrix for Stacked Model 2 (RF & DT)
plt.figure(figsize=(8, 6))
cm_stack2 = confusion_matrix(y_test, stack2_pred)
sns.heatmap(cm_stack2, annot=True, fmt='d', cmap='Greens')
plt.title('Confusion Matrix - Stacked Model (RF & DT)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

## STEP 7: MODEL EVALUATION AND PREDICTION
joblib.dump(stack1, 'stacked_model.joblib')
joblib.dump(scaler, 'scaler.joblib')
joblib.dump(stack2, 'best_model.joblib')

stack1_loaded = joblib.load('stacked_model.joblib')
scaler_loaded = joblib.load('scaler.joblib')
stack2_loaded = joblib.load('best_model.joblib')

# New data as DataFrame with proper feature names
new_data = pd.DataFrame([
    [9.375, 3.0625, 1.51],
    [6.995, 5.125, 0.3875],
    [0, 3.0625, 1.93],
    [9.4, 3, 1.8],
    [9.4, 3, 1.3]
], columns=X_train.columns)

print("\nMaintenance Steps Predictions:")
for i, coords in new_data.iterrows():
  
    coords_df = pd.DataFrame([coords.values], columns=X_train.columns)
    
  
    coords_scaled = scaler_loaded.transform(coords_df)
    pred1 = stack1_loaded.predict(coords_scaled)[0]
    
  
    pred2 = stack2_loaded.predict(coords_df)[0]
    
    print(f"Coordinates {coords.values} -> Stacked RF&SVM: {pred1}, Stacked RF&DT: {pred2}")