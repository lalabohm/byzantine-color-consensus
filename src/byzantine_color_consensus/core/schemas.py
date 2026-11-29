"""Shared data contracts between agents, orchestrator and consensus."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

HEX_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}$")


class ColorSample(BaseModel):
    """A color stimulus, identified by its sRGB hex code."""

    model_config = ConfigDict(frozen=True)

    hex: str
    lab: tuple[float, float, float] | None = None

    @field_validator("hex")
    @classmethod
    def _validate_hex(cls, value: str) -> str:
        if not HEX_PATTERN.match(value):
            raise ValueError(f"invalid hex color: {value!r} (expected '#rrggbb')")
        return value.lower()


class Vote(BaseModel):
    """A single agent's vote in a consensus round."""

    model_config = ConfigDict(frozen=True)

    agent_id: str = Field(min_length=1)
    choice: str = Field(min_length=1)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    rationale: str | None = None


class AgentOutput(BaseModel):
    """What every agent tool returns over MCP."""

    agent_id: str = Field(min_length=1)
    round: int = Field(ge=0)
    role: Literal["describer", "critic", "reviser", "judge"]
    output: dict
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    output_hash: str | None = None


ConsensusStatus = Literal["agreed", "no_quorum", "escalated"]


class ConsensusResult(BaseModel):
    """What the `consensus.aggregate` tool returns."""

    status: ConsensusStatus
    decision: str | None
    support: int | None = Field(default=None, ge=0)
    n: int = Field(ge=1)
    dissenters: list[str] = Field(default_factory=list)
    method: str
    weighted_score: dict[str, float] = Field(default_factory=dict)
    rounds: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _check_consistency(self) -> ConsensusResult:
        if self.status == "agreed" and self.decision is None:
            raise ValueError("an agreed result must have a decision")
        if self.status == "no_quorum" and self.decision is not None:
            raise ValueError("a no_quorum result must not have a decision")
        if self.support is not None and self.support > self.n:
            raise ValueError("support cannot exceed n")
        return self
