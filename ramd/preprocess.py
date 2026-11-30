"""Model Preprocessing (paper Sec. III-A): AADL graphs + RA grammar + labels -> Cleaned Model JSON."""
import argparse
import collections
import json
import os
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .config_utils import load_domain_config

XSI = "http://www.w3.org/2001/XMLSchema-instance"
XMI = "http://www.omg.org/XMI"


def load_ra_model(gramm_path: str) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (RA name, components, connectors) from a .gramm file."""
    root = ET.parse(gramm_path).getroot()
    ra_name = root.get("referenceArchitectureName", "Unknown Reference Architecture")
    components: List[Dict[str, Any]] = []
    connectors: List[Dict[str, Any]] = []

    for el in root.findall("raelements"):
        kind = el.get(f"{{{XSI}}}type")
        if kind == "gramm:RAComponent":
            comp_id = el.get(f"{{{XMI}}}id") or el.get("xmi:id")
            comp_name = el.get("name")
            components.append({
                "id": comp_id,
                "name": comp_name,
                "mandatory": el.get("mandatory") == "true",
                "incoming": el.get("incoming"),
                "outgoing": el.get("outgoing"),
                "tag": "raelements",
                "parent_id": None,
                "parent_name": None,
            })
            for ch in el.findall("child"):
                if ch.get(f"{{{XSI}}}type") == "gramm:RAComponent":
                    components.append({
                        "id": ch.get(f"{{{XMI}}}id") or ch.get("xmi:id"),
                        "name": ch.get("name"),
                        "mandatory": None,
                        "incoming": None,
                        "outgoing": None,
                        "tag": "child",
                        "parent_id": comp_id,
                        "parent_name": comp_name,
                    })
        elif kind == "gramm:RAConnector":
            connectors.append({
                "id": el.get(f"{{{XMI}}}id") or el.get("xmi:id"),
                "name": el.get("name"),
                "source": el.get("sourceRef"),
                "target": el.get("targetRef"),
                "bidirectional": el.get("bidirectional") == "true",
            })

    return ra_name, components, connectors


def keep_top_level(components, connectors):
    """Keep top-level RA components and the connectors among them."""
    top = [c for c in components if c["parent_id"] is None]
    ids = {c["id"] for c in top}
    return top, [c for c in connectors if c["source"] in ids and c["target"] in ids]


def normalize_name(s: Any) -> str:
    """Lowercase, split underscores/camelCase, drop punctuation."""
    if not isinstance(s, str):
        s = str(s) if s is not None else ""
    s = s.strip().replace("_", " ").replace("-", " ")
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def make_component_id(raw_name: str, used_ids: set) -> str:
    """Unique id 'comp_<slug>' (same scheme as the architecture models)."""
    base_id = f"comp_{normalize_name(raw_name).replace(' ', '_') or 'component'}"
    candidate, idx = base_id, 1
    while candidate in used_ids:
        idx += 1
        candidate = f"{base_id}_{idx}"
    used_ids.add(candidate)
    return candidate


def canonical_graph_id(s: Any) -> str:
    """'model_aaxl2' -> 'model.aaxl2' (CSV ids vs graph ids)."""
    if not isinstance(s, str) or not s.strip():
        return ""
    s = s.strip()
    if "." in s or "_" not in s:
        return s
    base, ext = s.rsplit("_", 1)
    return f"{base}.{ext}" if base and ext else s


def build_label_lookup(df: pd.DataFrame):
    """Index label rows per (graph, name) and globally per name."""
    df = df.copy()
    if "AADL_model" not in df.columns:
        raise ValueError("CSV must contain column 'AADL_model'")
    df["aadl_graph_id"] = df["AADL_model"].apply(canonical_graph_id)
    df["component_name_lower"] = df["component_name"].astype(str).str.lower().str.strip()
    df["normalized_name_proc"] = df["normalized_name"].astype(str).str.lower().str.strip()

    by_comp, by_norm = collections.defaultdict(list), collections.defaultdict(list)
    by_comp_global, by_norm_global = collections.defaultdict(list), collections.defaultdict(list)
    for idx, row in df.iterrows():
        g, c, n = row["aadl_graph_id"], row["component_name_lower"], row["normalized_name_proc"]
        by_comp[(g, c)].append(idx)
        by_norm[(g, n)].append(idx)
        by_comp_global[c].append(idx)
        by_norm_global[n].append(idx)
    return df, by_comp, by_norm, by_comp_global, by_norm_global


def _collect_rows(comp_key, norm_key, by_comp, by_norm) -> List[int]:
    idxs: List[int] = []
    for i in by_comp.get(comp_key, []) + by_norm.get(norm_key, []):
        if i not in idxs:
            idxs.append(i)
    return idxs


def ground_truth_for_node(node_name, graph_id, df, by_comp, by_norm, by_comp_global,
                          by_norm_global, ra_by_name, global_fallback=True) -> List[Dict[str, Any]]:
    """GT labels of a node: per-graph match first, then optional global name match."""
    comp_key = (node_name or "").strip().lower()
    norm_key = normalize_name(node_name)
    gkey = canonical_graph_id(graph_id)

    idxs = _collect_rows((gkey, comp_key), (gkey, norm_key), by_comp, by_norm)
    mode = "per_graph"
    if not idxs and global_fallback:
        idxs = _collect_rows(comp_key, norm_key, by_comp_global, by_norm_global)
        mode = "global_fallback"

    entries = []
    for i in idxs:
        ra_field = df.iloc[i].get("ra_component")
        ras = [p.strip(" ,") for p in ra_field.split("/") if p.strip(" ,")] if isinstance(ra_field, str) else []
        for ra_name in ras:
            comp = ra_by_name.get(ra_name)
            entries.append({
                "ra_name": ra_name,
                "ra_id": comp["id"] if comp else None,
                "confidence": 1,
                "source_row": int(i),
                "aadl_graph_id": gkey,
                "match_mode": mode,
            })
    return entries


def slugify_graph_id(graph_id: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", graph_id).strip("_")


def clean_model(graph_id, graph_data, labels, ra, sources, global_fallback=True) -> Optional[Dict[str, Any]]:
    """Cleaned Model of one AADL graph (connection layer) with GT labels."""
    if "connection" not in graph_data:
        return None
    df, by_comp, by_norm, by_comp_global, by_norm_global = labels
    ra_name, ra_components, ra_connectors = ra
    ra_by_name = {c["name"]: c for c in ra_components}
    nodes, edges = graph_data["connection"]["nodes"], graph_data["connection"]["edges"]

    used: set = set()
    comp_ids = {nid: make_component_id(info.get("name") or nid, used) for nid, info in nodes.items()}

    nodes_out = [{
        "id": comp_ids[nid],
        "graph_node_id": nid,
        "name": info.get("name"),
        "category": info.get("category"),
        "classifier": info.get("classifier"),
        "ports": info.get("ports", []),
        "ra_mappings": ground_truth_for_node(info.get("name"), graph_id, df, by_comp, by_norm,
                                             by_comp_global, by_norm_global, ra_by_name, global_fallback),
    } for nid, info in nodes.items()]

    edges_out = []
    for e in edges:
        attrs = e[2] if len(e) == 3 and isinstance(e[2], dict) else {}
        edges_out.append({
            "source": comp_ids.get(e[0], e[0]),
            "target": comp_ids.get(e[1], e[1]),
            "type": attrs.get("type"),
            "src_port": attrs.get("src_port"),
            "dst_port": attrs.get("dst_port"),
            "raw": attrs.get("raw"),
        })

    return {
        "graph_id": graph_id,
        "ra_reference": {"name": ra_name, "components": ra_components, "connectors": ra_connectors},
        "nodes": nodes_out,
        "edges": edges_out,
        "meta": {
            "source_graphs_file": sources[0],
            "source_ra_grammar": sources[1],
            "source_mapping_labels": sources[2],
            "enable_global_fallback": bool(global_fallback),
        },
    }


def preprocess_domain(domain: str, out_dir: Optional[str] = None, model: Optional[str] = None) -> List[str]:
    """Write Cleaned Model JSON files for a domain; return written paths."""
    cfg = load_domain_config(domain)["data"]
    pre = cfg["preprocess"]
    out_dir = out_dir or os.path.join("out", "cleaned", domain)
    os.makedirs(out_dir, exist_ok=True)

    ra_name, comps, conns = load_ra_model(cfg["ra_gramm_file"])
    if pre.get("top_level_ra_only", False):
        comps, conns = keep_top_level(comps, conns)
    labels = build_label_lookup(pd.read_csv(cfg["known_mappings_csv"]))
    with open(pre["graphs_file"], "r") as f:
        graphs = json.load(f)
    sources = (os.path.basename(pre["graphs_file"]), os.path.basename(cfg["ra_gramm_file"]),
               os.path.basename(cfg["known_mappings_csv"]))

    written = []
    for graph_id, graph_data in graphs.items():
        if model and model not in graph_id:
            continue
        obj = clean_model(graph_id, graph_data, labels, (ra_name, comps, conns), sources,
                          pre.get("global_label_fallback", True))
        if obj is None:
            continue
        path = os.path.join(out_dir, f"mapping_{slugify_graph_id(graph_id)}.json")
        with open(path, "w") as f:
            json.dump(obj, f, indent=2)
        written.append(path)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Cleaned Model JSON files from AADL graphs.")
    ap.add_argument("--domain", required=True, choices=["iot", "sdc", "sp"])
    ap.add_argument("--model", help="Only graphs whose id contains this string.")
    ap.add_argument("--out", help="Output folder (default: out/cleaned/<domain>).")
    args = ap.parse_args()
    paths = preprocess_domain(args.domain, args.out, args.model)
    print(f"Wrote {len(paths)} file(s) to {os.path.dirname(paths[0]) if paths else args.out}")


if __name__ == "__main__":
    main()
