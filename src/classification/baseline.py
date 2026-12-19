from sklearn.model_selection import cross_validate
from src.classification.evaluate import SCORING

def baseline_scores(pipeline, features, labels, cv):
    return cross_validate(pipeline, features, labels, cv=cv, scoring=SCORING,
                          n_jobs=-1, error_score="raise", return_train_score=True)
