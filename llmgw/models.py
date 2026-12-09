from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    ttft_base: float
    per_token: float
    capacity: int
    price_per_1k: float


PRICE_PER_1K: dict[str, float] = {
    "large": 0.020,
    "medium": 0.006,
    "small": 0.001,
}

DEFAULT_MODELS: dict[str, ModelSpec] = {
    "large": ModelSpec("large", 0.30, 0.002, 30_000, PRICE_PER_1K["large"]),
    "medium": ModelSpec("medium", 0.15, 0.001, 30_000, PRICE_PER_1K["medium"]),
    "small": ModelSpec("small", 0.08, 0.0005, 60_000, PRICE_PER_1K["small"]),
}

DEFAULT_MAX_QUEUE = 16
