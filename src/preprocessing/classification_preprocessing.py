from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUMERIC_COLUMNS = ["BookingYear", "IsRepeatedGuest"]
CATEGORICAL_COLUMNS = ["BookingMonth", "BookingDayOfWeek"]


def build_classification_preprocessor():
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_COLUMNS),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLUMNS),
    ])
