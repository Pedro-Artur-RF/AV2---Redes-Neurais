"""Utilidades compartilhadas (config, ordenação de versões, seeds)."""
import json, random
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path="configs/hyperparams.yaml"):
    with open(ROOT / path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def vkey(v: str):
    """'6.10' > '6.2' — compara versões numericamente, nunca como string/float."""
    return tuple(int(x) for x in str(v).split("."))


def p(cfg, key):
    return ROOT / cfg["paths"][key]


def load_meta(cfg):
    with open(p(cfg, "interim_dir" ) / "version_map.json", encoding="utf-8") as f:
        return json.load(f)
