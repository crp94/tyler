"""Exception hierarchy for TYLER."""

from __future__ import annotations

__all__ = ["TylerError", "ConfigurationError", "MatchingError", "DataError"]


class TylerError(Exception):
    """Base class for all TYLER errors."""


class ConfigurationError(TylerError):
    """Invalid :class:`tyler.config.EmulatorConfig` or CLI arguments."""


class MatchingError(TylerError):
    """No admissible match could be produced for an input window."""


class DataError(TylerError):
    """Reference data (GTS files, indicator store) is missing or malformed."""
