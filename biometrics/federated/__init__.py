"""Federated model integration, validation, projection, lifecycle, and client interfaces."""
from .model_contract import ModelContract, ModelState, BiometricProjectionNet, ArcFaceHead
from .model_loader import FederatedModelLoader, LoadedFederatedModel
from .projection_service import ProjectionService
from .compatibility import CompatibilityReport, validate_bundle_compatibility
from .model_manager import FederatedModelManager
from .client_interface import FederatedClientInterface, LocalFederatedClient
from .update_interface import ModelUpdateInterface, LocalModelUpdateBoundary

__all__ = [
    "ModelContract",
    "ModelState",
    "BiometricProjectionNet",
    "ArcFaceHead",
    "FederatedModelLoader",
    "LoadedFederatedModel",
    "ProjectionService",
    "CompatibilityReport",
    "validate_bundle_compatibility",
    "FederatedModelManager",
    "FederatedClientInterface",
    "LocalFederatedClient",
    "ModelUpdateInterface",
    "LocalModelUpdateBoundary",
]
