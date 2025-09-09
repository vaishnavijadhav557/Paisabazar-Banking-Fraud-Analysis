# Paisabazar-Banking-Fraud-Analysis
The project I worked on is called “Paisabazaar Banking Fraud Analysis – Credit Score Prediction”. This project is about understanding how financial data of customers can be used to predict their credit score. A credit score is like a report card for money management. It tells how responsible a person is with borrowing and repaying money.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ML utilities
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

data = pd.read_csv('/content/dataset-2.csv')
print(data.info())
print(data.describe())
print(data.isnull().sum())

# Drop identifiers (ID, Customer_ID, Name, SSN) if present
df = data.copy()
drop_cols = ['ID', 'Customer_ID', 'Name', 'SSN']
to_drop = [c for c in drop_cols if c in df.columns]
if to_drop:
    print("Dropping columns:", to_drop)
    df = df.drop(columns=to_drop)
else:
    print("No identifier columns to drop.")
display(df.head())

# Separate X and y and show target distribution
target = 'Credit_Score'
if target not in df.columns:
    raise ValueError(f"Target column '{target}' not found. Check column names.")

y_raw = df[target].astype(str)  # keep text for now
X_raw = df.drop(columns=[target])

print("Unique target values:", y_raw.unique())
sns.countplot(x=y_raw)
plt.title("Credit Score Distribution")
plt.show()

# Fill missing values
X = X_raw.copy()

# Numeric columns
num_cols = X.select_dtypes(include=['number']).columns
# Categorical columns
cat_cols = X.select_dtypes(exclude=['number']).columns

# Fill numeric columns with median (robust to outliers)
X[num_cols] = X[num_cols].fillna(X[num_cols].median())

# Fill categorical columns with mode (most frequent)
for c in cat_cols:
    X[c] = X[c].fillna(X[c].mode()[0])

# Verify no missing remain
print("Missing values after fill:")
print(X.isnull().sum().sum(), "total nulls")

# One-hot encode categorical features
X_encoded = pd.get_dummies(X, drop_first=True)  # drop_first avoids dummy variable trap
print("Shape before encoding:", X.shape)
print("Shape after encoding:", X_encoded.shape)

# Encode target labels
le = LabelEncoder()
# Remove rows where 'Credit_Score' is 'nan' before encoding and splitting
data_cleaned = df.dropna(subset=[target])
y_raw_cleaned = data_cleaned[target].astype(str)
X_raw_cleaned = data_cleaned.drop(columns=[target])

# Re-fill missing values on cleaned data
X = X_raw_cleaned.copy()
num_cols = X.select_dtypes(include=['number']).columns
cat_cols = X.select_dtypes(exclude=['number']).columns
X[num_cols] = X[num_cols].fillna(X[num_cols].median())
for c in cat_cols:
    X[c] = X[c].fillna(X[c].mode()[0])

# Re-encode categorical features on cleaned data
X_encoded = pd.get_dummies(X, drop_first=True)

y = le.fit_transform(y_raw_cleaned)  # e.g., Good -> 0, Poor -> 1, etc.
print("Classes mapped:", dict(zip(le.classes_, range(len(le.classes_)))))
print("Shape after cleaning and encoding:", X_encoded.shape)

# Train-test split with stratify (keeps class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

# Scale features (fit scaler on train only)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)  # learn mean/std from train
X_test = scaler.transform(X_test)        # apply same transform to test

# Train 5 models and evaluate (loop)
# Train and evaluate 5 models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier()
}

results = {}
fitted_models = {}

for name, mdl in models.items():
    print(f"\n--- Training: {name} ---")
    mdl.fit(X_train, y_train)            # fit() trains the model
    y_pred = mdl.predict(X_test)         # predict() makes predictions on test
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    results[name] = acc
    fitted_models[name] = mdl

# Compare accuracies
plt.figure(figsize=(9,5))
sns.barplot(x=list(results.keys()), y=list(results.values()))
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.xticks(rotation=20)
plt.show()

best_model_name = max(results, key=results.get)
print(f"🏆 Best model: {best_model_name} with accuracy {results[best_model_name]:.4f}")   

#  Confusion matrix for best model
best_model = fitted_models[best_model_name]
best_pred = best_model.predict(X_test)

cm = confusion_matrix(y_test, best_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(cmap="Blues")
plt.title(f"Confusion Matrix — {best_model_name}")
plt.show()


