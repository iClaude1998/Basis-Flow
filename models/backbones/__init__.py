"""The models BasisFlow can distil.  To add one, see ``base.py`` and enter its class here."""
from models.backbones.sana import SanaBackbone

BACKBONES = {"sana": SanaBackbone}


def build_backbone(cfg):
    """The backbone that ``cfg.backbone.name`` names, with the weights in ``cfg.paths.model``."""
    name = cfg.backbone.name
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; models/backbones/__init__.py has {', '.join(BACKBONES)}")
    return BACKBONES[name](cfg.backbone, cfg.paths.model)
