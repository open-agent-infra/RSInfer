"""Compatibility re-export of ``core.state.pool`` (moved outside the unit dir for cross-package sharing)."""

from core.state.pool import Admitted, Free, Holding, Pool, Reservation

__all__ = ["Admitted", "Free", "Holding", "Pool", "Reservation"]
