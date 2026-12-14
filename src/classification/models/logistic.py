from sklearn.linear_model import LogisticRegression


def build(seed):
    return LogisticRegression(max_iter=1000, random_state=seed)
