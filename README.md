# Ex. No. 4b: Machine Learning Model – Heart Disease Prediction

## Aim
To develop a Heart Disease Prediction model using machine learning classification algorithms and compare the performance of different models using suitable evaluation metrics.

## Objectives
- To understand machine learning classification.
- To analyze a heart disease dataset.
- To identify the input features and target variable.
- To preprocess the dataset.
- To divide the dataset into training and testing data.
- To train different classification models.
- To predict whether a patient has heart disease.
- To evaluate and compare the models.

## Introduction
- Machine Learning enables computers to learn patterns from data and make predictions.
- Classification is a supervised learning technique used to predict categories or classes.
- In this experiment, classification algorithms are used to predict whether a patient is likely to have heart disease.
- The output generally contains two classes:
  - `0` – No Heart Disease
  - `1` – Heart Disease

## Dataset
The dataset contains medical information about patients. Typical attributes include:

| Attribute | Description |
| :--- | :--- |
| **Age** | Age of the patient |
| **Sex** | Gender of the patient |
| **Chest Pain** | Type of chest pain |
| **Resting BP** | Resting blood pressure |
| **Cholesterol** | Cholesterol level |
| **Fasting Blood Sugar** | Blood sugar condition |
| **Resting ECG** | Resting electrocardiogram result |
| **Maximum Heart Rate** | Maximum heart rate achieved |
| **Exercise Angina** | Exercise-induced angina |
| **Oldpeak** | ST depression value |
| **Target** | Presence or absence of heart disease |

## Target Variable
- **Target** is the dependent variable.
- It indicates whether the patient has heart disease:
  - `0` → No Heart Disease
  - `1` → Heart Disease

## Data Preprocessing

### Steps
1. Load the dataset.
2. Display the first few records.
3. Check dataset shape.
4. Check data types.
5. Check missing values.
6. Handle missing values if present.
7. Separate features and target.
8. Encode categorical variables if required.
9. Split the dataset into training and testing data.
10. Apply feature scaling where required.

## Program

```python
from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 1. Load dataset
df = pd.read_csv('/content/drive/My Drive/heart_disease.csv')

print(df.head())
print("Dataset Shape:", df.shape)
df.info()
print("Missing Values:\n", df.isnull().sum())

# 2. Separate features and target
X = df.drop('target', axis=1)
y = df['target']

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Feature scaling
sc = StandardScaler()
Xtr = sc.fit_transform(X_train)
Xte = sc.transform(X_test)

# 5. Classification models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42),
    'SVM': SVC(kernel='rbf'),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}

# 6. Training, prediction and evaluation
predictions = {}

for name, model in models.items():

    if name in ['Decision Tree', 'Random Forest', 'Gradient Boosting']:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

    else:
        model.fit(Xtr, y_train)
        pred = model.predict(Xte)

    predictions[name] = pred

    print("\n", name)
    print("Accuracy :", accuracy_score(y_test, pred))
    print("Precision:", precision_score(y_test, pred))
    print("Recall   :", recall_score(y_test, pred))
    print("F1 Score :", f1_score(y_test, pred))

# 7. Confusion matrix
cm = confusion_matrix(y_test, predictions['Random Forest'])

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Random Forest")
plt.show()
```

## Model Comparison
| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.98% | 76.19% | 91.43% | 83.12% |
| KNN | 86.34% | 87.38% | 85.71% | 86.54% |
| Decision Tree | 98.54% | 100.00% | 97.14% | 98.55% |
| Random Forest | 100.00% | 100.00% | 100.00% | 100.00% |
| SVM | 92.68% | 91.67% | 94.29% | 92.96% |
| Gradient Boosting | 97.56% | 97.17% | 98.10% | 97.63% |

### Key Takeaways
- **Higher Accuracy** → Better overall classification.
- **Higher Precision** → Fewer false-positive predictions.
- **Higher Recall** → Better identification of patients with heart disease.
- **Higher F1-score** → Better balance between precision and recall.

> **Note:** For a medical prediction task, **recall** is particularly important because missing a patient who actually has the condition (false negative) is more critical than generating an extra positive prediction.



## OUTPUT

<img width="623" height="623" alt="Screenshot 2026-12-21 011300" src="https://github.com/user-attachments/assets/89eaee2a-12d0-48b4-be59-e1a88cdf73a4" />
<img width="602" height="566" alt="Screenshot 2026-12-21 011317" src="https://github.com/user-attachments/assets/69ba8f0e-066f-4033-b638-b43d41a98dff" />
<img width="337" height="817" alt="Screenshot 2026-12-21 011310" src="https://github.com/user-attachments/assets/94fa6f1a-0e21-46b5-9aff-425f01d6c558" />


OUTPUT LINK: https://colab.research.google.com/drive/1i-9t2oTQqI2FSppZkAZarRn1TbYF6akw?usp=sharing



## Conclusion
Thus, machine learning classification models were successfully applied for heart disease prediction, and their performance was compared using standard classification evaluation metrics.
