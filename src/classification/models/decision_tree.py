from sklearn.tree import DecisionTreeClassifier


def build(seed):
    return DecisionTreeClassifier(random_state=seed)
