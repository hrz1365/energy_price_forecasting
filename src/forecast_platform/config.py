from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class PipelineConfig:
    raw: Dict[str, Any]

    @property
    def mode(self) -> str:
        return self.raw["mode"]

    @property
    def experiment_name(self) -> str:
        return self.raw["experiment_name"]

    @property
    def model_registry_name(self) -> str:
        return self.raw["model_registry_name"]

    @property
    def data_sources(self) -> Dict[str, Any]:
        return self.raw["data_sources"]

    @property
    def forecasting_setup(self) -> Dict[str, Any]:
        return self.raw["forecasting_setup"]

    @property
    def pipeline_steps(self) -> Dict[str, Any]:
        return self.raw["pipeline_steps"]

    @property
    def training(self) -> Dict[str, Any]:
        return self.raw["training"]

    @property
    def inference(self) -> Dict[str, Any]:
        return self.raw["inference"]


def load_config(config_path: str | Path) -> PipelineConfig:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    required = [
        "mode",
        "experiment_name",
        "model_registry_name",
        "data_sources",
        "forecasting_setup",
        "pipeline_steps",
        "training",
        "inference",
    ]
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    if raw["mode"] not in {"train", "inference"}:
        raise ValueError("mode must be 'train' or 'inference'")

    return PipelineConfig(raw=raw)
