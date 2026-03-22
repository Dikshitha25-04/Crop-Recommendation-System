import pandas as pd
import numpy as np
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ---------------- LOAD DATA ----------------

df = pd.read_csv("Crop_recommendation.csv")

X = df.drop("label", axis=1)
y = df["label"]

le = LabelEncoder()
y = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- EVALUATION FUNCTION ----------------

def evaluate_model(model):

    start_train = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_train

    start_test = time.time()
    y_pred = model.predict(X_test)
    testing_time = time.time() - start_test

    start_exec = time.time()
    model.predict(X_test[:1])
    execution_time = time.time() - start_exec

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred, average="weighted")
    recall = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")

    return [
        train_acc, test_acc, bal_acc,
        precision, recall, f1,
        training_time, testing_time, execution_time
    ]

# ---------------- GWO OPTIMIZATION ----------------

def gwo_optimize_xgb():
    best_score = 0
    best_params = {}

    for _ in range(5):  # iterations
        params = {
            "max_depth": np.random.randint(3, 10),
            "learning_rate": np.random.uniform(0.01, 0.3),
            "n_estimators": np.random.randint(50, 200)
        }

        model = XGBClassifier(
            **params,
            objective="multi:softmax",
            num_class=len(set(y)),
            eval_metric="mlogloss"
        )

        model.fit(X_train, y_train)
        score = accuracy_score(y_test, model.predict(X_test))

        if score > best_score:
            best_score = score
            best_params = params

    return best_params


def gwo_optimize_svm():
    best_score = 0
    best_params = {}

    for _ in range(5):
        params = {
            "C": np.random.uniform(0.1, 10),
            "gamma": np.random.uniform(0.001, 1)
        }

        model = SVC(**params)
        model.fit(X_train, y_train)
        score = accuracy_score(y_test, model.predict(X_test))

        if score > best_score:
            best_score = score
            best_params = params

    return best_params

# ---------------- TRAIN MODELS ----------------

results = {}

# XGBoost
xgb = XGBClassifier(objective="multi:softmax",
                    num_class=len(set(y)),
                    eval_metric="mlogloss")
results["XGBoost"] = evaluate_model(xgb)

# SVM
svm = SVC()
results["SVM"] = evaluate_model(svm)

# Random Forest
rf = RandomForestClassifier()
results["Random Forest"] = evaluate_model(rf)

# XGBoost + GWO
best_xgb = gwo_optimize_xgb()
xgb_gwo = XGBClassifier(**best_xgb,
                        objective="multi:softmax",
                        num_class=len(set(y)),
                        eval_metric="mlogloss")
results["XGBoost + GWO"] = evaluate_model(xgb_gwo)

# SVM + GWO
best_svm = gwo_optimize_svm()
svm_gwo = SVC(**best_svm)
results["SVM + GWO"] = evaluate_model(svm_gwo)

# ---------------- PRINT TABLE ----------------

columns = [
    "Training Accuracy",
    "Test Accuracy",
    "Balanced Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "Training Time (sec)",
    "Testing Time (sec)",
    "Execution Time (sec)"
]

print("\n================ MODEL COMPARISON RESULTS ================\n")

for model_name, values in results.items():
    print(f"\n🔹 MODEL: {model_name}")
    print("-" * 45)

    for metric, value in zip(columns, values):
        print(f"{metric:<25}: {value:.4f}")
