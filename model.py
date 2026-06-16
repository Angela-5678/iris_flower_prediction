from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import pickle


# ---------------------------------
# Step 1: Load Dataset
# ---------------------------------


iris = load_iris()


X = iris.data
y = iris.target


print("Dataset Loaded Successfully")
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)


# ---------------------------------
# Step 2: Train Test Split
# ---------------------------------


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# ---------------------------------
# Step 3: Feature Scaling
# ---------------------------------


scaler = StandardScaler()


X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ---------------------------------
# Step 4: Model Training
# ---------------------------------


model = LogisticRegression(
    max_iter=200
)


model.fit(X_train_scaled, y_train)


# ---------------------------------
# Step 5: Prediction
# ---------------------------------


y_pred = model.predict(X_test_scaled)


# ---------------------------------
# Step 6: Evaluation
# ---------------------------------


accuracy = accuracy_score(y_test, y_pred)


print("\nAccuracy:", round(accuracy * 100, 2), "%")


print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ---------------------------------
# Step 7: Save Model
# ---------------------------------


pickle.dump(model, open('model.pkl', 'wb'))


# ---------------------------------
# Step 8: Save Scaler
# ---------------------------------


pickle.dump(scaler, open('scaler.pkl', 'wb'))


print("\nModel Saved Successfully")
print("Scaler Saved Successfully")


