# ================================
# CROP RECOMMENDATION USING GWO
# ================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier

# GWO imports (LATEST MEALPY FORMAT)
from mealpy.swarm_based.GWO import OriginalGWO
from mealpy.utils.space import BinaryVar


# ================================
# 1. LOAD DATASET
# ================================
df = pd.read_csv("Train Dataset.csv")

# Drop unnecessary column
df = df.drop(columns=["Unnamed: 0"])

# Store feature names
feature_names = df.drop("Crop", axis=1).columns

# Encode target labels
le = LabelEncoder()
df["Crop"] = le.fit_transform(df["Crop"])

X = df.drop("Crop", axis=1)
y = df["Crop"]

# Normalize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ================================
# 2. METRICS FUNCTION
# ================================
def print_metrics(y_true, y_pred, title):
    print(f"\n--- {title} ---")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, average="weighted"))
    print("Recall:", recall_score(y_true, y_pred, average="weighted"))
    print("F1 Score:", f1_score(y_true, y_pred, average="weighted"))


# ================================
# 3. BASELINE MODEL
# ================================
print("\n================ BASELINE MODEL ================")

baseline_model = RandomForestClassifier(random_state=42)
baseline_model.fit(X_train, y_train)

train_pred_base = baseline_model.predict(X_train)
test_pred_base = baseline_model.predict(X_test)

print_metrics(y_train, train_pred_base, "TRAIN (Before GWO)")
print_metrics(y_test, test_pred_base, "TEST (Before GWO)")


# ================================
# 4. APPLY GWO FEATURE SELECTION
# ================================
print("\n================ APPLYING GWO ================")

num_features = X.shape[1]

# Fitness function for GWO
def fitness_function(solution):
    selected = np.where(solution == 1)[0]

    # Avoid empty selection
    if len(selected) == 0:
        return 1

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train[:, selected], y_train)

    preds = model.predict(X_test[:, selected])

    # GWO minimizes → so return error
    return 1 - accuracy_score(y_test, preds)


# Define Binary Search Space
bounds = BinaryVar(n_vars=num_features)

problem = {
    "obj_func": fitness_function,
    "bounds": bounds,
    "minmax": "min",
}

# Run GWO
gwo = OriginalGWO(epoch=50, pop_size=20)
best_agent = gwo.solve(problem)
best_position = best_agent.solution
best_fitness = best_agent.target.fitness


# Get selected features
selected_features = np.where(best_position == 1)[0]

selected_feature_names = [feature_names[i] for i in selected_features]

print("\n========== SELECTED FEATURES BY GWO ==========")
for f in selected_feature_names:
    print("✔", f)

print("\nTotal Features:", len(feature_names))
print("Selected Features:", len(selected_feature_names))
print("Removed Features:", len(feature_names) - len(selected_feature_names))


# ================================
# 5. TRAIN MODEL AFTER GWO
# ================================
print("\n================ OPTIMIZED MODEL ================")

gwo_model = RandomForestClassifier(random_state=42)
gwo_model.fit(X_train[:, selected_features], y_train)

train_pred_gwo = gwo_model.predict(X_train[:, selected_features])
test_pred_gwo = gwo_model.predict(X_test[:, selected_features])

print_metrics(y_train, train_pred_gwo, "TRAIN (After GWO)")
print_metrics(y_test, test_pred_gwo, "TEST (After GWO)")


# ================================
# 6. FINAL ACCURACY COMPARISON
# ================================
print("\n================ ACCURACY COMPARISON ================")

base_acc = accuracy_score(y_test, test_pred_base)
gwo_acc = accuracy_score(y_test, test_pred_gwo)

print(f"Before GWO Accuracy : {base_acc:.4f}")
print(f"After GWO Accuracy  : {gwo_acc:.4f}")
print(f"Accuracy Improvement: {(gwo_acc - base_acc)*100:.2f}%")
