"""iris_features.py — Feast feature definitions for the IRIS MLOps pipeline."""
from datetime import timedelta
from feast import Entity, FeatureView, FileSource, FeatureService, Field
from feast.types import Float32, String

# ── Data Source ───────────────────────────────────────────────────────────────
# Feast FileSource requires Parquet in this version (not CSV).
iris_source = FileSource(
    path="data/iris_data_adapted_for_feast.parquet",
    event_timestamp_column="event_timestamp",
    created_timestamp_column="created_timestamp",
)

# ── Entity ────────────────────────────────────────────────────────────────────
iris_entity = Entity(
    name="iris_id",
    description="Unique identifier for an iris sample group",
)

# ── Feature View ──────────────────────────────────────────────────────────────
# ttl=30 days: only rows within 30 days of the query timestamp are valid.
# Field replaces Feature in this feast version; feast.types replaces ValueType.
iris_feature_view = FeatureView(
    name="iris_features",
    entities=[iris_entity],
    ttl=timedelta(days=30),
    schema=[
        Field(name="sepal_length", dtype=Float32),
        Field(name="sepal_width",  dtype=Float32),
        Field(name="petal_length", dtype=Float32),
        Field(name="petal_width",  dtype=Float32),
        Field(name="species",      dtype=String),
    ],
    source=iris_source,
)

# ── Feature Service ───────────────────────────────────────────────────────────
iris_feature_service = FeatureService(
    name="iris_classification_service",
    features=[iris_feature_view],
)