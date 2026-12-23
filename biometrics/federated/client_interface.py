"""Federated client integration boundaries (remote training intentionally disabled by default)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from biometrics.config import settings
from .model_manager import FederatedModelManager


class FederatedClientInterface(ABC):
    @abstractmethod
    def get_model_metadata(self) -> Dict[str, Any]:
        pass

    @abstractmethod
    def load_global_model(self, model_path: str) -> Dict[str, Any]:
        pass

    @abstractmethod
    def prepare_local_dataset(self) -> Dict[str, Any]:
        pass

    @abstractmethod
    def get_update_status(self) -> Dict[str, Any]:
        pass


class LocalFederatedClient(FederatedClientInterface):
    """Edge client adapter prepared for future Flower/FedProx integration."""

    def __init__(self, model_manager: FederatedModelManager) -> None:
        self.model_manager = model_manager

    def get_model_metadata(self) -> Dict[str, Any]:
        status = self.model_manager.get_status()
        return {
            "client_id": settings.fl_client_id,
            "remote_fl_enabled": settings.fl_remote_enabled,
            "server_configured": bool(settings.fl_server_url),
            "mode": "local_inference_only" if not settings.fl_remote_enabled else "configured_pending_integration",
            "active_model": status.get("active_model"),
            "model_state": status.get("state"),
        }

    def load_global_model(self, model_path: str) -> Dict[str, Any]:
        return self.model_manager.activate_model(model_path)

    def prepare_local_dataset(self) -> Dict[str, Any]:
        return {
            "ready": False,
            "status": "NOT_CONNECTED",
            "message": (
                "Local federated training dataset export is an integration boundary. "
                "No biometric data is transmitted or exported without explicit FL server integration."
            ),
        }

    def get_update_status(self) -> Dict[str, Any]:
        return {
            "remote_fl_enabled": settings.fl_remote_enabled,
            "sync_status": "DISABLED_BY_DEFAULT",
            "distributed_training_operational": False,
            "note": (
                "This edge node supports local projection inference, model validation, "
                "and versioned activation. Remote Flower aggregation is not active."
            ),
        }
