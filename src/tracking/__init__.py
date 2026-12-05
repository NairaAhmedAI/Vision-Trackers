"""Person 6 - Data Association & Appearance-Aware Tracking Logic."""

from src.tracking.association import (
    FEATURE_DIM,
    extract_appearance,
    extract_appearances,
    cosine_distance_matrix,
    update_appearance_ema,
    associate_fused,
    associate_reid,
)

__all__ = [
    "FEATURE_DIM",
    "extract_appearance",
    "extract_appearances",
    "cosine_distance_matrix",
    "update_appearance_ema",
    "associate_fused",
    "associate_reid",
]
