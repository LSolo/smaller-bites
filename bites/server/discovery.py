"""Model discovery - finds all downloaded LLMs on the system.

Scans common directories for:
- HuggingFace cache (~/.cache/huggingface/hub)
- GGUF files (common locations)
- Ollama models
- LM Studio models
- llama.cpp models
- Custom directories
"""

import os
import sys
import json
import glob
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class DiscoveredModel:
    """Represents a discovered LLM on the system."""
    name: str
    path: str
    model_type: str          # "transformers", "gguf", "ollama", "lmstudio", "safetensors"
    size_gb: float = 0.0
    metadata: Dict = field(default_factory=dict)
    loadable: bool = True


class ModelDiscovery:
    """Scans the system for all available LLMs."""

    # Common directories to scan
    SCAN_PATHS = {
        "huggingface": [
            "~/.cache/huggingface/hub",
            "~/.cache/huggingface",
        ],
        "gguf": [
            "~/models",
            "~/llm-models",
            "~/Downloads",
            "~/Documents/models",
            "~/AI/models",
            "~/gguf-models",
            "C:/AI/models",
            "C:/models",
            "D:/models",
            "D:/AI/models",
        ],
        "ollama": [
            "~/.ollama/models",
            "C:/Users/*/.ollama/models",
        ],
        "lmstudio": [
            "~/.cache/lm-studio/models",
            "C:/Users/*/.cache/lm-studio/models",
        ],
        "safetensors": [
            "~/.cache/huggingface/hub",
        ],
    }

    # File patterns for each model type
    FILE_PATTERNS = {
        "gguf": ["*.gguf"],
        "safetensors": ["*.safetensors"],
        "transformers": ["config.json", "pytorch_model.bin", "model.safetensors"],
        "ollama": ["*"],
        "lmstudio": ["*"],
    }

    def __init__(self, extra_paths: Optional[List[str]] = None):
        self.extra_paths = extra_paths or []
        self._models: Dict[str, DiscoveredModel] = {}

    def discover_all(self) -> List[DiscoveredModel]:
        """Run full discovery across all known locations."""
        self._models.clear()

        # Scan each category
        self._discover_huggingface()
        self._discover_gguf()
        self._discover_ollama()
        self._discover_lmstudio()
        self._discover_extra_paths()

        return list(self._models.values())

    def _expand_path(self, path: str) -> List[Path]:
        """Expand a path with ~ and wildcards."""
        expanded = os.path.expanduser(path)
        expanded = os.path.expandvars(expanded)

        if "*" in expanded:
            return [Path(p) for p in glob.glob(expanded) if os.path.isdir(p)]
        else:
            p = Path(expanded)
            return [p] if p.exists() and p.is_dir() else []

    def _discover_huggingface(self):
        """Discover models in HuggingFace cache."""
        for pattern in self.SCAN_PATHS["huggingface"]:
            for base in self._expand_path(pattern):
                if not base.exists():
                    continue

                # HuggingFace cache structure: models--org--name/snapshots/hash/
                for models_dir in base.glob("models--*"):
                    snapshots_dir = models_dir / "snapshots"
                    if not snapshots_dir.exists():
                        continue

                    # Extract model name from directory name
                    name = models_dir.name.replace("models--", "").replace("--", "/")

                    # Find the latest snapshot
                    snapshots = sorted(snapshots_dir.iterdir(), reverse=True)
                    if not snapshots:
                        continue

                    latest = snapshots[0]
                    size = self._get_dir_size(latest)

                    self._add_model(DiscoveredModel(
                        name=name,
                        path=str(latest),
                        model_type="transformers",
                        size_gb=size,
                        metadata={"source": "huggingface", "cache_dir": str(models_dir)},
                    ))

    def _discover_gguf(self):
        """Discover GGUF model files."""
        for pattern in self.SCAN_PATHS["gguf"]:
            for base in self._expand_path(pattern):
                if not base.exists():
                    continue

                for gguf_file in base.rglob("*.gguf"):
                    name = gguf_file.stem
                    size = gguf_file.stat().st_size / (1024 ** 3)

                    self._add_model(DiscoveredModel(
                        name=name,
                        path=str(gguf_file),
                        model_type="gguf",
                        size_gb=size,
                        metadata={"source": "filesystem", "format": "gguf"},
                    ))

    def _discover_ollama(self):
        """Discover Ollama models."""
        for pattern in self.SCAN_PATHS["ollama"]:
            for base in self._expand_path(pattern):
                if not base.exists():
                    continue

                # Method 1: Scan for HuggingFace-style model dirs directly under models/
                # (e.g., ~/.ollama/models/Dolphin3.0-Llama3.1-8B/)
                for model_dir in base.iterdir():
                    if not model_dir.is_dir():
                        continue
                    # Skip blobs/ and manifests/ subdirectories
                    if model_dir.name in ("blobs", "manifests"):
                        continue
                    # Check for config.json to confirm it's a model
                    config_file = model_dir / "config.json"
                    if config_file.exists():
                        size = self._get_dir_size(model_dir)
                        self._add_model(DiscoveredModel(
                            name=model_dir.name,
                            path=str(model_dir),
                            model_type="ollama",
                            size_gb=size,
                            metadata={"source": "ollama", "format": "transformers"},
                        ))

                # Method 2: Scan manifests/ for additional models
                manifests_dir = base / "manifests"
                blobs_dir = base / "blobs"

                if manifests_dir.exists():
                    for manifest_dir in manifests_dir.iterdir():
                        if not manifest_dir.is_dir():
                            continue
                        for manifest_file in manifest_dir.iterdir():
                            try:
                                with open(manifest_file) as f:
                                    manifest = json.load(f)
                                name = f"ollama/{manifest_dir.name}"
                                size = 0
                                if blobs_dir.exists():
                                    for layer in manifest.get("layers", []):
                                        digest = layer.get("digest", "").replace(":", "-")
                                        blob_path = blobs_dir / digest
                                        if blob_path.exists():
                                            size += blob_path.stat().st_size
                                size_gb = size / (1024 ** 3) if size > 0 else 0

                                self._add_model(DiscoveredModel(
                                    name=name,
                                    path=str(manifest_dir),
                                    model_type="ollama",
                                    size_gb=size_gb,
                                    metadata={"source": "ollama", "manifest": manifest},
                                ))
                            except (json.JSONDecodeError, OSError):
                                continue

    def _discover_lmstudio(self):
        """Discover LM Studio models."""
        for pattern in self.SCAN_PATHS["lmstudio"]:
            for base in self._expand_path(pattern):
                if not base.exists():
                    continue

                for model_dir in base.iterdir():
                    if not model_dir.is_dir():
                        continue

                    # LM Studio stores GGUF files in subdirectories
                    gguf_files = list(model_dir.rglob("*.gguf"))
                    if gguf_files:
                        name = model_dir.name
                        size = sum(f.stat().st_size for f in gguf_files) / (1024 ** 3)

                        self._add_model(DiscoveredModel(
                            name=name,
                            path=str(model_dir),
                            model_type="lmstudio",
                            size_gb=size,
                            metadata={
                                "source": "lmstudio",
                                "files": [str(f) for f in gguf_files],
                            },
                        ))

    def _discover_extra_paths(self):
        """Discover models in user-specified extra paths."""
        for path in self.extra_paths:
            p = Path(os.path.expanduser(path))
            if not p.exists():
                continue

            if p.is_file() and p.suffix == ".gguf":
                size = p.stat().st_size / (1024 ** 3)
                self._add_model(DiscoveredModel(
                    name=p.stem,
                    path=str(p),
                    model_type="gguf",
                    size_gb=size,
                    metadata={"source": "custom"},
                ))
            elif p.is_dir():
                for gguf_file in p.rglob("*.gguf"):
                    size = gguf_file.stat().st_size / (1024 ** 3)
                    self._add_model(DiscoveredModel(
                        name=gguf_file.stem,
                        path=str(gguf_file),
                        model_type="gguf",
                        size_gb=size,
                        metadata={"source": "custom"},
                    ))

    def _add_model(self, model: DiscoveredModel):
        """Add a model, avoiding duplicates by path."""
        if model.path not in self._models:
            self._models[model.path] = model

    @staticmethod
    def _get_dir_size(path: Path) -> float:
        """Get total size of a directory in GB."""
        total = 0
        try:
            for f in path.rglob("*"):
                if f.is_file():
                    total += f.stat().st_size
        except (OSError, PermissionError):
            pass
        return total / (1024 ** 3)

    def get_by_name(self, name: str) -> Optional[DiscoveredModel]:
        """Find a model by name (fuzzy match)."""
        name_lower = name.lower()
        for model in self._models.values():
            if name_lower in model.name.lower():
                return model
        return None

    def get_by_type(self, model_type: str) -> List[DiscoveredModel]:
        """Get all models of a specific type."""
        return [m for m in self._models.values() if m.model_type == model_type]
