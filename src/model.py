from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_FEATURES = [
    "cutting_speed_m_min",
    "feed_mm_rev",
    "depth_of_cut_mm",
    "material_hardness_hb",
]
CATEGORICAL_FEATURES = ["coolant_type", "tool_material"]
TARGET = "tool_life_min"


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Ön işleme + regresyon modelini tek pipeline içinde döndürür."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=350,
        max_depth=14,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
