"""Experiment configuration, read from a YAML file and validated with Pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from byzantine_color_consensus.faults.byzantine import Strategy


class JudgesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n: int = Field(default=3, ge=1)
    n_byzantine: int = Field(default=0, ge=0)
    strategy: Strategy = Strategy.ALWAYS_WRONG
    jnd: float = Field(default=2.0, gt=0)

    @model_validator(mode="after")
    def _check(self) -> JudgesConfig:
        if self.n_byzantine > self.n:
            raise ValueError("n_byzantine cannot be larger than n")
        return self


class ExperimentConfig(BaseModel):
    """Everything needed to rerun an experiment exactly."""

    model_config = ConfigDict(extra="forbid")

    experiment: str = Field(default="e1_discrimination", pattern=r"^[a-z0-9_]+$")
    seed: int = 0
    trials_per_level: int = Field(default=300, ge=1)
    judges: JudgesConfig = Field(default_factory=JudgesConfig)
    aggregation: Literal["majority", "reputation"] = "majority"
    beta: float = Field(default=0.6, gt=0, lt=1)
    min_weight: float = Field(default=0.05, ge=0, lt=1)
    transport: Literal["local", "mcp"] = "local"
    urls: list[str] = Field(default_factory=list)
    consensus_url: str | None = None
    timeout_s: float = Field(default=2.0, gt=0)

    @model_validator(mode="after")
    def _check_transport(self) -> ExperimentConfig:
        if self.transport == "mcp" and len(self.urls) != self.judges.n:
            raise ValueError("with transport 'mcp', give exactly one URL per judge")
        if self.transport == "local" and (self.urls or self.consensus_url):
            raise ValueError("urls and consensus_url are only used with transport 'mcp'")
        return self

    @property
    def honest_ids(self) -> set[str]:
        """The last n_byzantine judges are the Byzantine ones, as in build_judges."""
        honest = self.judges.n - self.judges.n_byzantine
        return {f"AG{i + 1}" for i in range(honest)}


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    return ExperimentConfig.model_validate(data)
