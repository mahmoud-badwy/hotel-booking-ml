from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
MODEL_NAMES = ["logistic", "decision_tree", "random_forest"]

def get_model(name, seed=42):
    if name == "logistic":
        return LogisticRegression(max_iter=1000)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    raise ValueError(f"Unknown classifier: {name}")
