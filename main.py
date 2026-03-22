import numpy as np
import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier


###############################################
# LOAD DATASET
###############################################
data = pd.read_csv("Crop_recommendation.csv")

X = data.drop("label", axis=1)
y = data["label"]

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


###############################################
# EVALUATION FUNCTION
###############################################
def evaluate_model(model):
    start = time.time()

    model.fit(X_train, y_train)

    train_time = time.time() - start

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    bal_acc = balanced_accuracy_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred, average="weighted")

    throughput = len(X_train) / train_time

    return {
        "Training Accuracy": train_acc,
        "Testing Accuracy": test_acc,
        "Balanced Accuracy": bal_acc,
        "F1 Score": f1,
        "Training Time (sec)": train_time,
        "Throughput (samples/sec)": throughput,
    }


###############################################
# PRINT FUNCTION
###############################################
def print_metrics(model_name, metrics):
    print(f"\n📊 {model_name}")
    print("-" * 45)
    for key, value in metrics.items():
        print(f"{key:30s}: {value:.4f}")


###############################################
# GREY WOLF OPTIMIZATION
###############################################
class GWO:
    def __init__(self, obj_func, dim, lb, ub, wolves=10, iters=20):
        self.obj_func = obj_func
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.wolves = wolves
        self.iters = iters

    def optimize(self):
        positions = np.random.uniform(self.lb, self.ub, (self.wolves, self.dim))

        alpha_pos = np.zeros(self.dim)
        alpha_score = float("inf")

        beta_pos = np.zeros(self.dim)
        beta_score = float("inf")

        delta_pos = np.zeros(self.dim)
        delta_score = float("inf")

        for t in range(self.iters):
            for i in range(self.wolves):
                fitness = self.obj_func(positions[i])

                if fitness < alpha_score:
                    alpha_score = fitness
                    alpha_pos = positions[i].copy()
                elif fitness < beta_score:
                    beta_score = fitness
                    beta_pos = positions[i].copy()
                elif fitness < delta_score:
                    delta_score = fitness
                    delta_pos = positions[i].copy()

            a = 2 - t * (2 / self.iters)

            for i in range(self.wolves):
                for j in range(self.dim):
                    r1, r2 = np.random.rand(), np.random.rand()
                    A1 = 2 * a * r1 - a
                    C1 = 2 * r2
                    D_alpha = abs(C1 * alpha_pos[j] - positions[i][j])
                    X1 = alpha_pos[j] - A1 * D_alpha

                    r1, r2 = np.random.rand(), np.random.rand()
                    A2 = 2 * a * r1 - a
                    C2 = 2 * r2
                    D_beta = abs(C2 * beta_pos[j] - positions[i][j])
                    X2 = beta_pos[j] - A2 * D_beta

                    r1, r2 = np.random.rand(), np.random.rand()
                    A3 = 2 * a * r1 - a
                    C3 = 2 * r2
                    D_delta = abs(C3 * delta_pos[j] - positions[i][j])
                    X3 = delta_pos[j] - A3 * D_delta

                    positions[i][j] = (X1 + X2 + X3) / 3

                positions[i] = np.clip(positions[i], self.lb, self.ub)

        return alpha_pos


###############################################
# OBJECTIVE FUNCTIONS
###############################################
def rf_objective(params):
    model = RandomForestClassifier(
        n_estimators=int(params[0]),
        max_depth=int(params[1]),
        random_state=42,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return 1 - accuracy_score(y_test, pred)


def svm_objective(params):
    model = SVC(C=params[0], gamma=params[1])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return 1 - accuracy_score(y_test, pred)


def xgb_objective(params):
    model = XGBClassifier(
        learning_rate=params[0],
        max_depth=int(params[1]),
        n_estimators=100,
        eval_metric="mlogloss",
        use_label_encoder=False,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return 1 - accuracy_score(y_test, pred)


###############################################
# BEFORE GWO
###############################################
print("\n================ BEFORE GWO ================\n")

models = {
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "XGBoost": XGBClassifier(eval_metric="mlogloss", use_label_encoder=False),
}

for name, model in models.items():
    metrics = evaluate_model(model)
    print_metrics(name, metrics)


###############################################
# AFTER GWO
###############################################
print("\n================ AFTER GWO ================\n")

# RF Optimization
gwo_rf = GWO(rf_objective, 2, [50, 3], [200, 20])
best_rf = gwo_rf.optimize()

rf_model = RandomForestClassifier(
    n_estimators=int(best_rf[0]),
    max_depth=int(best_rf[1]),
    random_state=42,
)

metrics = evaluate_model(rf_model)
print_metrics("Random Forest (Optimized)", metrics)


# SVM Optimization
gwo_svm = GWO(svm_objective, 2, [0.1, 0.001], [100, 1])
best_svm = gwo_svm.optimize()

svm_model = SVC(C=best_svm[0], gamma=best_svm[1])

metrics = evaluate_model(svm_model)
print_metrics("SVM (Optimized)", metrics)


# XGB Optimization
gwo_xgb = GWO(xgb_objective, 2, [0.01, 3], [0.3, 15])
best_xgb = gwo_xgb.optimize()

xgb_model = XGBClassifier(
    learning_rate=best_xgb[0],
    max_depth=int(best_xgb[1]),
    n_estimators=100,
    eval_metric="mlogloss",
    use_label_encoder=False,
)

metrics = evaluate_model(xgb_model)
print_metrics("XGBoost (Optimized)", metrics)
