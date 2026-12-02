"""Chargement de la configuration (YAML) et résolution des chemins."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

DEFAULT_CONFIG_NAME = "pipeline.yaml"

# Compatibilité ascendante : si pipeline.yaml est absent, on retombe sur
# default.yaml (ancien nom). Un avertissement est émis pour inciter à migrer.
_LEGACY_CONFIG_NAME = "default.yaml"


class Config:
    """Wrapper d'accès pointé au dict de configuration + chemins résolus."""

    def __init__(self, data: Dict[str, Any], config_dir: Path, root: Path):
        self._data = data
        self.config_dir = config_dir
        self.root = root

    # -- accès pointé ------------------------------------------------------ #
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, name: str) -> Dict[str, Any]:
        value = self.get(name, {})
        return value if isinstance(value, dict) else {}

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def as_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self._data)

    # -- chemins ----------------------------------------------------------- #
    def path(self, key: str) -> Path:
        """Résout un chemin relatif de la configuration par rapport à root."""
        raw = self.get(f"paths.{key}")
        if raw is None:
            raise KeyError(f"chemin non défini dans la configuration : paths.{key}")
        return (self.root / str(raw)).resolve()

    @property
    def raw_dir(self) -> Path:
        return self.path("raw_recordings").parent

    # -- surcharge --------------------------------------------------------- #
    def override(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self._data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value


def find_config_dir(explicit: Optional[str] = None) -> Path:
    if explicit:
        p = Path(explicit).resolve()
        if p.is_dir():
            return p
        return p.parent
    # recherche ascendante
    here = Path.cwd().resolve()
    for candidate in [here, *here.parents]:
        for name in (DEFAULT_CONFIG_NAME, _LEGACY_CONFIG_NAME):
            if (candidate / "configs" / name).exists():
                return (candidate / "configs").resolve()
    return (here / "configs").resolve()


def load_config(
    config_path: Optional[str] = None,
    root: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Config:
    """Charge configs/default.yaml (ou le fichier fourni) et résout la racine."""
    config_dir = find_config_dir(config_path)
    if config_path:
        path = Path(config_path)
    else:
        # compatibilité : pipeline.yaml canonique, default.yaml en repli
        if (config_dir / DEFAULT_CONFIG_NAME).exists():
            path = config_dir / DEFAULT_CONFIG_NAME
        elif (config_dir / _LEGACY_CONFIG_NAME).exists():
            path = config_dir / _LEGACY_CONFIG_NAME
        else:
            path = config_dir / DEFAULT_CONFIG_NAME
    if path.is_dir():
        path = path / DEFAULT_CONFIG_NAME
    data: Dict[str, Any] = {}
    if path.exists():
        if path.name == _LEGACY_CONFIG_NAME:
            import sys as _sys
            print(f"[avertissement] configuration legacy chargée : {path}. "
                  f"Migrez vers pipeline.yaml.", file=_sys.stderr)
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    else:
        raise FileNotFoundError(f"configuration introuvable : {path}")

    # racine du dataset : chemins relatifs au fichier de config -> dossier parent
    if root:
        root_path = Path(root).resolve()
    else:
        configured = data.get("paths", {}).get("root", "data")
        root_path = (config_dir.parent / str(configured)).resolve()

    cfg = Config(data, config_dir, root_path)
    for dotted, value in (overrides or {}).items():
        cfg.override(dotted, value)
    return cfg


def load_sources(config: Config) -> Dict[str, Any]:
    """Charge configs/sources.yaml (registre des sources autorisées)."""
    path = config.config_dir / "sources.yaml"
    if not path.exists():
        return {"sources": []}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {"sources": []}


def relative_to_root(config: Config, path: os.PathLike | str) -> str:
    """Chemin relatif POSIX par rapport à la racine du dataset (portable)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(config.root).as_posix()
    except ValueError:
        return p.as_posix()
