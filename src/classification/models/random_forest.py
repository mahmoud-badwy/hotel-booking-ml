from sklearn.ensemble import RandomForestClassifier


def build(seed):
    return RandomForestClassifier(n_estimators=50, n_jobs=1, random_state=seed)
