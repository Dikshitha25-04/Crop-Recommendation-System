import numpy as np
import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score

# ----------------------------
# Load Dataset
# ----------------------------
data = pd.read_csv("Crop_recommendation.csv")

X = data[['N','P','K','temperature','humidity','ph','rainfall']]
y = data['label']

feature_names = X.columns

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# RANDOM FOREST BEFORE GWO
# ----------------------------
print("\n=========== RANDOM FOREST BEFORE GWO ===========")

start = time.time()

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

train_time = time.time() - start

train_pred = rf.predict(X_train)
test_pred = rf.predict(X_test)

print("Training Accuracy:", accuracy_score(y_train, train_pred))
print("Test Accuracy:", accuracy_score(y_test, test_pred))
print("Balanced Accuracy:", balanced_accuracy_score(y_test, test_pred))
print("Precision:", precision_score(y_test, test_pred, average='weighted'))
print("Recall:", recall_score(y_test, test_pred, average='weighted'))
print("F1 Score:", f1_score(y_test, test_pred, average='weighted'))
print("Training Time:", train_time)


# ----------------------------
# GWO FUNCTIONS
# ----------------------------

def enforce_5_features(solution):

    ones = np.where(solution == 1)[0]

    if len(ones) > 5:
        remove = np.random.choice(ones, len(ones)-5, replace=False)
        solution[remove] = 0

    elif len(ones) < 5:
        zeros = np.where(solution == 0)[0]
        add = np.random.choice(zeros, 5-len(ones), replace=False)
        solution[add] = 1

    return solution


def gwo_feature_selection(X_train, y_train, wolves=8, iterations=20):

    n_features = X_train.shape[1]

    population = np.random.randint(0,2,(wolves,n_features))

    for i in range(wolves):
        population[i] = enforce_5_features(population[i])

    alpha, beta, delta = None, None, None
    alpha_score, beta_score, delta_score = -1, -1, -1

    for iter in range(iterations):

        for i in range(wolves):

            selected = population[i]
            X_selected = X_train.iloc[:, selected.astype(bool)]

            model = RandomForestClassifier()
            model.fit(X_selected, y_train)

            score = model.score(X_selected, y_train)

            if score > alpha_score:
                alpha_score = score
                alpha = population[i].copy()

            elif score > beta_score:
                beta_score = score
                beta = population[i].copy()

            elif score > delta_score:
                delta_score = score
                delta = population[i].copy()

        a = 2 - iter*(2/iterations)

        for i in range(wolves):

            for j in range(n_features):

                r1, r2 = np.random.rand(), np.random.rand()
                A1 = 2*a*r1 - a
                C1 = 2*r2
                D_alpha = abs(C1*alpha[j] - population[i][j])
                X1 = alpha[j] - A1*D_alpha

                r1, r2 = np.random.rand(), np.random.rand()
                A2 = 2*a*r1 - a
                C2 = 2*r2
                D_beta = abs(C2*beta[j] - population[i][j])
                X2 = beta[j] - A2*D_beta

                r1, r2 = np.random.rand(), np.random.rand()
                A3 = 2*a*r1 - a
                C3 = 2*r2
                D_delta = abs(C3*delta[j] - population[i][j])
                X3 = delta[j] - A3*D_delta

                population[i][j] = (X1 + X2 + X3)/3
                population[i][j] = 1 if population[i][j] > 0.5 else 0

            population[i] = enforce_5_features(population[i])

    return alpha


# ----------------------------
# APPLY GWO
# ----------------------------
print("\n=========== APPLYING GWO ===========")

best_solution = gwo_feature_selection(X_train, y_train)

selected_features = feature_names[best_solution.astype(bool)]

print("\nSelected Features by GWO:")
print(list(selected_features))


# ----------------------------
# RANDOM FOREST AFTER GWO
# ----------------------------

X_train_gwo = X_train[selected_features]
X_test_gwo = X_test[selected_features]

print("\n=========== RANDOM FOREST + GWO ===========")

start = time.time()

rf_gwo = RandomForestClassifier(n_estimators=100, random_state=42)
rf_gwo.fit(X_train_gwo, y_train)

train_time_gwo = time.time() - start

train_pred_gwo = rf_gwo.predict(X_train_gwo)
test_pred_gwo = rf_gwo.predict(X_test_gwo)

print("Training Accuracy:", accuracy_score(y_train, train_pred_gwo))
print("Test Accuracy:", accuracy_score(y_test, test_pred_gwo))
print("Balanced Accuracy:", balanced_accuracy_score(y_test, test_pred_gwo))
print("Precision:", precision_score(y_test, test_pred_gwo, average='weighted'))
print("Recall:", recall_score(y_test, test_pred_gwo, average='weighted'))
print("F1 Score:", f1_score(y_test, test_pred_gwo, average='weighted'))
print("Training Time:", train_time_gwo)
