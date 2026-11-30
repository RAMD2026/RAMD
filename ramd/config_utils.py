"""Config loading: base + variant + domain (all paths relative to the repo root)."""
import copy
import os
from pathlib import Path
from typing import Any, Dict, List

import yaml


def _repo_root() -> Path:
    """Source checkout (editable install) or, otherwise, the current directory."""
    here = Path(__file__).resolve().parents[1]
    return here if (here / "configs").is_dir() else Path.cwd()


REPO_ROOT = _repo_root()
CONFIG_DIR = REPO_ROOT / "configs"
DOMAINS = ["iot", "sdc", "sp"]


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive dict merge; lists and scalars in `extra` replace those in `base`."""
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def list_variants() -> List[str]:
    return sorted(p.stem for p in (CONFIG_DIR / "variants").glob("*.yml"))


def load_domain_config(domain: str) -> Dict[str, Any]:
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain '{domain}'. Choose from {DOMAINS}.")
    return load_config(str(CONFIG_DIR / "domains" / f"{domain}.yml"))


def load_run_config(domain: str, variant: str) -> Dict[str, Any]:
    """Merged config: base.yml <- variants/<variant>.yml <- its domain_overrides <- domains/<domain>.yml."""
    if variant not in list_variants():
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list_variants()}.")
    cfg = load_config(str(CONFIG_DIR / "base.yml"))
    var = load_config(str(CONFIG_DIR / "variants" / f"{variant}.yml"))
    overrides = var.pop("domain_overrides", {}) or {}
    cfg = _merge(cfg, var)
    cfg = _merge(cfg, overrides.get(domain, {}))
    cfg = _merge(cfg, load_domain_config(domain))
    cfg["mapping"]["mapping_knowledge_csv_path"] = cfg["data"]["known_mappings_csv"]
    cfg["run"] = {"domain": domain, "variant": variant}
    return cfg


def load_ra_descriptions(path: str) -> Dict[str, str]:
    """Read RA_spec lines '<RA component>: <description>'."""
    desc_map: Dict[str, str] = {}
    if not path:
        return desc_map
    if not os.path.exists(path):
        print(f"[WARN] RA description file not found: {path}")
        return desc_map

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            name, desc = line.split(":", 1)
            name = name.strip()
            if name:
                desc_map[name] = desc.strip()

    return desc_map
