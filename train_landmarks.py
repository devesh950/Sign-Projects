import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import joblib

print("Loading data...")

# load CSV
data = pd.read_csv("landmarks.csv", header=None)

# split features & labels
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

print("Splitting data...")

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training model...")

# model
model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500)
model.fit(X_train, y_train)

# accuracy
acc = model.score(X_test, y_test)
print("Accuracy:", acc)

# save model
joblib.dump(model, "model.pkl")

print("Model saved as model.pkl")