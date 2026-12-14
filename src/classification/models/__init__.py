from . import logistic, random_forest, decision_tree

MODELS = {
    "logistic": logistic,
    "random_forest": random_forest,
    "decision_tree": decision_tree,
}
MODEL_NAMES = list(MODELS)


def get_model(name, seed):
    return MODELS[name].build(seed)
