# shared/config.py
from pathlib import Path
import yaml
from functools import lru_cache

@lru_cache(maxsize=1)
def load_config():
    """Load project-wide paths from config/project_paths.yaml (+ optional local override)."""
    root = Path(__file__).resolve().parents[1]  # repo root
    default = root / "config" / "project_paths.yaml"
    local = root / "config" / "project_paths.local.yaml"

    with default.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if local.exists():
        with local.open("r", encoding="utf-8") as f:
            over = yaml.safe_load(f) or {}
        # shallow merge
        for k, v in over.items():
            if isinstance(v, dict) and k in cfg:
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg, root

def get_input(key):
    """Return absolute path for a given input key."""
    cfg, root = load_config()
    return root / cfg["inputs"][key]

def get_output(key):
    """Return absolute path for a given output key."""
    cfg, root = load_config()
    path = root / cfg["outputs"][key]
    path.mkdir(parents=True, exist_ok=True)
    return path
