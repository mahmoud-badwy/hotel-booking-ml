from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.features.classification_features import NUMERIC, POLICIES

def build_classification_preprocessor(policy="P1"):
    numeric = [name for name in POLICIES[policy] if name in NUMERIC]
    categorical = [name for name in POLICIES[policy] if name not in NUMERIC]
    numbers = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categories = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("numeric", numbers, numeric), ("categorical", categories, categorical)])
