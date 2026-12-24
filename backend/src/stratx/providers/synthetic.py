"""Synthetic provider implementation, kept outside the internal domain contracts."""

from __future__ import annotations

from dataclasses import dataclass

from stratx.domain.models import Dataset, SourceLabel
from stratx.synthetic.generator import generate_dataset


@dataclass(frozen=True)
class SyntheticDataProvider:
    """Generate labeled synthetic fixtures without external API access."""

    seed: int = 7
    series_count: int = 6
    team_count: int = 4
    map_count: int = 3
    source_label: SourceLabel = SourceLabel.SYNTHETIC

    def load_dataset(self) -> Dataset:
        """Generate a reproducible dataset using the configured generator parameters."""
        if self.source_label is not SourceLabel.SYNTHETIC:
            raise ValueError("synthetic provider source_label must remain SYNTHETIC")
        return generate_dataset(
            seed=self.seed,
            series_count=self.series_count,
            team_count=self.team_count,
            map_count=self.map_count,
        )
