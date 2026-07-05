"""iris_features.py — Feast feature definitions for IRIS MLOps pipeline."""
from datetime import timedelta
from feast import Entity, Feature, FeatureView, FileSource, FeatureService
from feast.types import Float32, String, Int64

# ── Data Source ───────────────────────────────────────────────────────────────
# Points to the Feast-adapted IRIS CSV.
# event_timestamp_column tells Feast which column to use for point-in-time joins.
# created_timestamp_column is used to resolve ties (latest-created row wins).
iris_source = FileSource(
    path="data/iris_data_adapted_for_feast.csv",
    event_timestamp_column="event_timestamp",
    created_timestamp_column="created_timestamp",
)

# ── Entity ────────────────────────────────────────────────────────────────────
# iris_id uniquely identifies each iris sample group in the dataset.
# It is the join key between the entity DataFrame and the feature view.
iris_entity = Entity(
    name="iris_id",
    description="Unique identifier for an iris sample group",
)

# ── Feature View ──────────────────────────────────────────────────────────────
# Maps the four numeric IRIS features to the entity and data source.
# ttl=timedelta(days=30): Feast will only consider rows within 30 days
# of the query timestamp as valid feature values.
iris_feature_view = FeatureView(
    name="iris_features",
    entities=[iris_entity],
    ttl=timedelta(days=30),
    schema=[
        Feature(name="sepal_length", dtype=Float32),
        Feature(name="sepal_width",  dtype=Float32),
        Feature(name="petal_length", dtype=Float32),
        Feature(name="petal_width",  dtype=Float32),
        Feature(name="species",      dtype=String),
    ],
    source=iris_source,
)

# ── Feature Service ───────────────────────────────────────────────────────────
# Groups related feature views for a named retrieval contract.
# Training and inference both call this service by name.
iris_feature_service = FeatureService(
    name="iris_classification_service",
    features=[iris_feature_view],
)