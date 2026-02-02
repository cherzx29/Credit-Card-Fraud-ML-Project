import pandas as pd
import numpy as np
# Split the data into features and target variable
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("creditcard.csv")

# Total Rows and columns
print(df.shape)
# Prints the first 5 rows of the df
print(df.head())
# Count how many frauds and normal transaction are in the set
print(df["Class"].value_counts())

X = df.drop(columns = ["Class"])
y = df["Class"]

# Ensuring the columns match the model input
print("X shape: " + str(X.shape))
print("Y shape: " + str(y.shape))

# _train is to see what the model can learn from the preivous transactions
# _test is to see how well the model can predict new transactions
# We split the data so the model can learn from one part and be tested on new data, 
# use 20% for testing, keep the results the same every time we run it, and make sure the fraud ratio stays realistic.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=42, stratify=y)

print("X_train shape: " + str(X_train.shape))
print("X_test shape: " + str(X_test.shape))
print("y_train shape: " + str(y_train.shape))
print("y_test shape: " + str(y_test.shape))

# This will standardize all features so they have similar scales
scaler = StandardScaler()

# This learns the mean and standard deviation from X_train
X_train_scaled = scaler.fit_transform(X_train)

# We do NOT fit again on X_test to avoid leaking future information
X_test_scaled = scaler.transform(X_test)

print("X_train_scaled shape:", X_train_scaled.shape)
print("X_test_scaled shape:", X_test_scaled.shape)

# Add and train the regression model to ensure how well it can predict frauds
lr = LogisticRegression(max_iter = 2000, class_weight = "balanced")

#Trains the modle using the scaled training data
lr.fit(X_train_scaled, y_train)

lr_probs = lr.predict_proba(X_test_scaled)[:, 1]
lr_preds = (lr_probs >= 0.5).astype(int)

print("\n================ Logistic Regression Results ================")
print("Detection Accuracy:", roc_auc_score(y_test, lr_probs))
print("Results Breakdown:\n", confusion_matrix(y_test, lr_preds))
print("\nClassification Report:\n", classification_report(y_test, lr_preds, digits=4))

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample"
)

rf.fit(X_train, y_train)


# Evaluate the Random Forest model using fraud probabilities and classification metrics
rf_probs = rf.predict_proba(X_test)[:, 1]
rf_preds = (rf_probs >= 0.5).astype(int)

print("\n================ Random Forest Results ================")
print("Detection Accuracy:", roc_auc_score(y_test, rf_probs))
print("Results Breakdown:\n", confusion_matrix(y_test, rf_preds))
print("\nClassification Report:\n", classification_report(y_test, rf_preds, digits=4))

thresholds = np.arange(0.05, 0.55, 0.05)
best_t = 0.5
best_f1 = 0.0

print("\n================ Threshold Tuning (Random Forest) ================")

for t in thresholds:
    preds_t = (rf_probs >= t).astype(int)
    report = classification_report(y_test, preds_t, output_dict=True)
    fraud_f1 = report["1"]["f1-score"]

    print(f"Threshold {t:.2f} -> Fraud F1: {fraud_f1:.4f}")

    if fraud_f1 > best_f1:
        best_f1 = fraud_f1
        best_t = t

print("\nBest threshold for fraud F1:", best_t)
print("Best fraud F1:", best_f1)


# Apply the best threshold to produce the final fraud detection results
final_preds = (rf_probs >= best_t).astype(int)

print("\n================ Final Random Forest @ Best Threshold ================")
print("Results Breakdown:\n", confusion_matrix(y_test, final_preds))
print("\nClassification Report:\n", classification_report(y_test, final_preds, digits=4))



