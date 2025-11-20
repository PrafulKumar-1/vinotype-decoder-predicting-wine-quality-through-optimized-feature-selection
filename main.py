import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_selection import SelectFromModel

# Generate synthetic wine quality data
np.random.seed(42)
n_samples = 150
data = {
    'fixed acidity': np.random.rand(n_samples) * 10,
    'volatile acidity': np.random.rand(n_samples) * 2,
    'citric acid': np.random.rand(n_samples) * 1,
    'residual sugar': np.random.rand(n_samples) * 15,
    'chlorides': np.random.rand(n_samples) * 0.6,
    'free sulfur dioxide': np.random.rand(n_samples) * 70,
    'total sulfur dioxide': np.random.rand(n_samples) * 300,
    'density': 0.98 + np.random.rand(n_samples) * 0.05,
    'pH': 3 + np.random.rand(n_samples) * 1.5,
    'sulphates': np.random.rand(n_samples) * 1.5,
    'alcohol': 8 + np.random.rand(n_samples) * 6,
    'quality': np.random.randint(3, 9, n_samples) # Quality scores from 3 to 8
}

df = pd.DataFrame(data)

# Split data into features (X) and target (y)
X = df.drop('quality', axis=1)
y = df['quality']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Feature selection using Random Forest and SelectFromModel
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

selector = SelectFromModel(rf_model, threshold='mean') # You can adjust the threshold
selector.fit(X_train, y_train)

selected_features = X_train.columns[selector.get_support()]

# Transform training and testing data to use only selected features
X_train_selected = selector.transform(X_train)
X_test_selected = selector.transform(X_test)

# Train a new Random Forest model using only the selected features
rf_model_selected = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model_selected.fit(X_train_selected, y_train)

# Make predictions on the test set
y_pred = rf_model_selected.predict(X_test_selected)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy with selected features: {accuracy:.4f}")
print("Classification Report with selected features:\n", classification_report(y_test, y_pred, zero_division=1))

print("\nSelected Features:")
print(selected_features)