"""Backbone registry.

    backbone = build_backbone(cfg)          # cfg.backbone.name selects the class, cfg.paths.model the weights

A backbone module registers itself on import::

    @register("sana")
    class SanaBackbone(Backbone): ...

Modules are imported lazily, so adding ``models/backbones/<name>.py`` is all it takes to make
``backbone=<name>`` available.
"""
from __future__ import annotations

import importlib
import pkgutil

from models.backbones.base import Backbone, Cond, TimeGrid

__all__ = ["Backbone", "Cond", "TimeGrid", "register", "available", "build_backbone"]

_REGISTRY = {}


def register(name):
    def decorator(cls):
        if not issubclass(cls, Backbone):
            raise TypeError(f"{cls.__name__} is not a Backbone")
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return decorator


def available():
    """Names of the backbones that have a module in this package (no model code is imported)."""
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if m.name != "base")


def backbone_class(name):
    if name not in _REGISTRY:
        if name not in available():
            raise ValueError(f"unknown backbone {name!r}; available: {', '.join(available())}")
        importlib.import_module(f"{__name__}.{name}")
    return _REGISTRY[name]


def build_backbone(cfg) -> Backbone:
    """``cfg`` is the full run configuration (uses ``cfg.backbone`` and ``cfg.paths.model``)."""
    return backbone_class(str(cfg.backbone.name))(cfg.backbone, cfg.paths.model)
