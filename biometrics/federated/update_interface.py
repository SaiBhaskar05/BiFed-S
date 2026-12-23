"""Boundary interface for future federated model update synchronization."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class ModelUpdateInterface(ABC):
    @abstractmethod
    def check_for_updates(self) -> Dict[str, Any]:
        pass

    @abstractmethod
    def submit_local_update(self, update_payload: Dict[str, Any]) -> Dict[str, Any]:
        pass


class LocalModelUpdateBoundary(ModelUpdateInterface):
    """Explicit offline placeholder — never fabricates remote server sync success."""

    def check_for_updates(self) -> Dict[str, Any]:
        return {
            "connected": False,
            "update_available": False,
            "status": "REMOTE_UPDATE_SERVER_NOT_CONFIGURED",
        }

    def submit_local_update(self, update_payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "accepted": False,
            "status": "NOT_IMPLEMENTED_REMOTE_FL_DISABLED",
            "message": "Remote FL gradient/weight submission is disabled in this local phase.",
        }
