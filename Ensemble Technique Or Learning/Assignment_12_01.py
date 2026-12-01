import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load data
data = load_wine()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Original model comparison
models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
}

print("Model comparison")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"{name:<15}: {accuracy:.4f}")

# Problem 1: effect of number of trees on Random Forest
n_trees_list = [10, 50, 100, 200, 500]
test_accuracies = []

print("\nRandom Forest: effect of n_estimators")
for n in n_trees_list:
    rf = RandomForestClassifier(n_estimators=n, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    test_accuracies.append(acc)
    print(f"n_estimators={n:<4} -> Test Accuracy: {acc:.4f}")

# Plot
plt.figure(figsize=(8, 5))
plt.plot(n_trees_list, test_accuracies, marker='o', linestyle='-')
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("Testing Accuracy")
plt.title("Effect of Number of Trees on Random Forest Accuracy")
plt.xticks(n_trees_list)
plt.grid(True)
plt.show()