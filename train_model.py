import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# 1. Load Dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Create & Fit KNN Model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

# 5. Evaluate (Medical convention: 1 = malignant, 0 = benign)
y_pred = knn.predict(X_test_scaled)
y_test_medical = (y_test == 0).astype(int)
y_pred_medical = (y_pred == 0).astype(int)
y_prob_malignant = knn.predict_proba(X_test_scaled)[:, 0]

cm = confusion_matrix(y_test_medical, y_pred_medical)
TN, FP, FN, TP = cm.ravel()

print("Accuracy    :", round(accuracy_score(y_test, y_pred), 4))
print("Precision   :", round(precision_score(y_test_medical, y_pred_medical), 4))
print("Recall      :", round(recall_score(y_test_medical, y_pred_medical), 4))
print("F1 Score    :", round(f1_score(y_test_medical, y_pred_medical), 4))
print("Specificity :", round(TN / (TN + FP), 4))
print("AUC         :", round(roc_auc_score(y_test_medical, y_prob_malignant), 4))

# 6. Save Scaler, Model, and Feature Names
joblib.dump(
    {
        "scaler": scaler,
        "model": knn,
        "feature_names": list(data.feature_names),
    },
    "model.joblib",
)
print("Saved model.joblib successfully.")