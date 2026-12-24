"""Data-provider boundaries and source-isolation checks."""

from stratx.providers.base import DataProvider, GridDataProvider, LocalFixtureProvider
from stratx.providers.synthetic import SyntheticDataProvider

__all__ = ["DataProvider", "GridDataProvider", "LocalFixtureProvider", "SyntheticDataProvider"]
