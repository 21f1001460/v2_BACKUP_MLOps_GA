"""iris_features.py — Feast feature definitions for IRIS MLOps pipeline."""
from datetime import timedelta
from feast import Entity, Feature, FeatureView, FileSource, FeatureService
from feast.value_type import ValueType

# ── Data Source ───────────────────────────────────────────────────────────────
iris_source = FileSource(
    path="data/iris_data_adapted_for_feast.csv",
    event_timestamp_column="event_timestamp",
    created_timestamp_column="created_timestamp",
)

# ── Entity ────────────────────────────────────────────────────────────────────
iris_entity = Entity(
    name="iris_id",
    value_type=ValueType.INT64,
    description="Unique identifier for an iris sample group",
)

# ── Feature View ──────────────────────────────────────────────────────────────
iris_feature_view = FeatureView(
    name="iris_features",
    entities=["iris_id"],
    ttl=timedelta(days=30),
    features=[
        Feature(name="sepal_length", dtype=ValueType.FLOAT),
        Feature(name="sepal_width",  dtype=ValueType.FLOAT),
        Feature(name="petal_length", dtype=ValueType.FLOAT),
        Feature(name="petal_width",  dtype=ValueType.FLOAT),
        Feature(name="species",      dtype=ValueType.STRING),
    ],
    source=iris_source,
)

# ── Feature Service ───────────────────────────────────────────────────────────
iris_feature_service = FeatureService(
    name="iris_classification_service",
    features=[iris_feature_view],
)