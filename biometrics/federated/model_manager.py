"""Federated model lifecycle manager: incoming -> validate -> atomic activate -> rollback."""
from __future__ import annotations

import json
import logging
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from biometrics.config import settings
from .model_contract import ModelState
from .model_loader import FederatedModelLoader, LoadedFederatedModel
from .projection_service import ProjectionService

log = logging.getLogger("bifeds.federated.manager")


class FederatedModelManager:
    """Manages active/previous/incoming federated model packages atomically."""

    def __init__(
        self,
        loader: Optional[FederatedModelLoader] = None,
        projection: Optional[ProjectionService] = None,
        active_dir: Optional[Path] = None,
        incoming_dir: Optional[Path] = None,
        previous_dir: Optional[Path] = None,
    ) -> None:
        self.loader = loader or FederatedModelLoader(device="cpu")
        self.projection = projection or ProjectionService()
        self.active_dir = Path(active_dir or settings.federated_active_dir)
        self.incoming_dir = Path(incoming_dir or settings.federated_incoming_dir)
        self.previous_dir = Path(previous_dir or settings.federated_previous_dir)
        self._lock = threading.Lock()
        self._state: ModelState = ModelState.NOT_INSTALLED
        self._active: Optional[LoadedFederatedModel] = None
        self._last_error: str = ""
        self._last_validation: Optional[Dict[str, Any]] = None

    @property
    def state(self) -> ModelState:
        return self._state

    @property
    def active_model(self) -> Optional[LoadedFederatedModel]:
        return self._active

    def load_active_if_present(self) -> ModelState:
        with self._lock:
            pt_files = sorted(self.active_dir.glob("*.pt"))
            if not pt_files:
                self._state = ModelState.NOT_INSTALLED
                self._active = None
                self.projection.set_model(None)
                self._last_error = "No federated model installed in models/federated/active/."
                return self._state

            self._state = ModelState.LOADING
            try:
                loaded = self.loader.load(pt_files[0])
                self._active = loaded
                self.projection.set_model(loaded)
                self._state = ModelState.READY
                self._last_error = ""
                self._last_validation = loaded.compatibility.to_dict()
                log.info("Activated federated model %s", loaded.contract.model_version)
            except ValueError as e:
                self._active = None
                self.projection.set_model(None)
                self._state = ModelState.INCOMPATIBLE
                self._last_error = str(e)
            except Exception as e:
                self._active = None
                self.projection.set_model(None)
                self._state = ModelState.ERROR
                self._last_error = str(e)
            return self._state

    def validate_model_file(self, model_path: str | Path, manifest_path: Optional[str | Path] = None) -> Dict[str, Any]:
        """Validate a candidate model file without altering the active model."""
        try:
            loaded = self.loader.load(model_path, manifest_path=manifest_path)
            result = {
                "valid": True,
                "state": ModelState.READY.value,
                "contract": loaded.contract.to_public_dict(),
                "compatibility": loaded.compatibility.to_dict(),
                "artifact_path": str(loaded.artifact_path),
            }
            self._last_validation = result
            return result
        except ValueError as e:
            return {"valid": False, "state": ModelState.INCOMPATIBLE.value, "error": str(e)}
        except Exception as e:
            return {"valid": False, "state": ModelState.VALIDATION_FAILED.value, "error": str(e)}

    def activate_model(self, model_path: str | Path, manifest_path: Optional[str | Path] = None) -> Dict[str, Any]:
        """Validate, rotate active -> previous, install new -> active, and hot-swap atomically."""
        src = Path(model_path).resolve()
        # First validate before touching active directory
        loaded = self.loader.load(src, manifest_path=manifest_path)

        with self._lock:
            # Backup current active files into previous/
            if any(self.active_dir.iterdir()):
                for old in self.previous_dir.glob("*"):
                    if old.is_file():
                        old.unlink()
                for cur in self.active_dir.glob("*"):
                    if cur.is_file():
                        shutil.copy2(cur, self.previous_dir / cur.name)

            # Clear active/ and copy new validated model (+ manifest if present)
            for cur in self.active_dir.glob("*"):
                if cur.is_file():
                    cur.unlink()
            dest = self.active_dir / src.name
            shutil.copy2(src, dest)

            m_src = Path(manifest_path).resolve() if manifest_path else (src.parent / "manifest.json")
            if m_src.is_file():
                shutil.copy2(m_src, self.active_dir / "manifest.json")

            reloaded = self.loader.load(dest)
            self._active = reloaded
            self.projection.set_model(reloaded)
            self._state = ModelState.READY
            self._last_error = ""
            self._last_validation = reloaded.compatibility.to_dict()

            return {
                "success": True,
                "state": self._state.value,
                "contract": reloaded.contract.to_public_dict(),
                "compatibility": reloaded.compatibility.to_dict(),
            }

    def rollback_to_previous(self) -> Dict[str, Any]:
        with self._lock:
            prev_pts = sorted(self.previous_dir.glob("*.pt"))
            if not prev_pts:
                return {"success": False, "message": "No previous model available for rollback."}
            loaded = self.loader.load(prev_pts[0])
            for cur in self.active_dir.glob("*"):
                if cur.is_file():
                    cur.unlink()
            for p in self.previous_dir.glob("*"):
                if p.is_file():
                    shutil.copy2(p, self.active_dir / p.name)
            dest = self.active_dir / prev_pts[0].name
            self._active = self.loader.load(dest)
            self.projection.set_model(self._active)
            self._state = ModelState.READY
            self._last_error = ""
            return {"success": True, "state": self._state.value, "model_version": loaded.contract.model_version}

    def get_status(self) -> Dict[str, Any]:
        incoming_files = [p.name for p in sorted(self.incoming_dir.glob("*.pt"))]
        previous_files = [p.name for p in sorted(self.previous_dir.glob("*.pt"))]
        return {
            "state": self._state.value,
            "is_ready": self._state == ModelState.READY and self._active is not None,
            "error": self._last_error or None,
            "active_model": self._active.contract.to_public_dict() if self._active else None,
            "incoming_models": incoming_files,
            "previous_models": previous_files,
            "last_validation": self._last_validation,
        }
