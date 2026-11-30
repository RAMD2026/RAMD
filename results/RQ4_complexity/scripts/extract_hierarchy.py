"""RQ4 hierarchy metric: containment depth of each AADL component, from data/graphs/*.json."""
import collections
import csv
import glob
import json
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_CSV = Path(__file__).resolve().parents[1] / "data" / "hierarchy_metrics.csv"

# domain key -> (cleaned-model folder, graphs file)
DOMAINS = {
    "iot": ("data/cleaned/iot", "data/graphs/SMART_HOME_graphs.json"),
    "smartparking": ("data/cleaned/sp", "data/graphs/SMART_PARKING_graphs.json"),
    "selfdriving": ("data/cleaned/sdc", "data/graphs/SELF_DRIVING_CAR_graphs.json"),
}


def containment_depths(graph: Dict) -> Tuple[Dict[str, int], set]:
    """Depth of every node in the containment tree (root system = 0) and the set of contained nodes."""
    children, contained = collections.defaultdict(list), set()
    for src, dst, *_ in graph["containment"]["edges"]:
        children[src].append(dst)
        contained.add(dst)
    depth: Dict[str, int] = {}
    stack = [(n, 0) for n in graph["containment"]["nodes"] if n not in contained]
    while stack:
        node, d = stack.pop()
        if node not in depth:
            depth[node] = d
            stack.extend((c, d + 1) for c in children[node])
    return depth, contained


def main() -> None:
    rows = []
    for domain, (cleaned_dir, graphs_file) in DOMAINS.items():
        graphs = json.load(open(REPO_ROOT / graphs_file, encoding="utf-8"))
        for jp in sorted(glob.glob(str(REPO_ROOT / cleaned_dir / "*.json"))):
            graph_id = json.load(open(jp, encoding="utf-8"))["graph_id"]
            depth, contained = containment_depths(graphs[graph_id])
            nodes = list(graphs[graph_id]["connection"]["nodes"])
            depths = [depth.get(n, 0) for n in nodes]
            rows.append({
                "graph_id": graph_id,
                "domain": domain,
                "hierarchy_max_depth": max(depths) if depths else 0,
                "hierarchy_avg_depth": round(sum(depths) / len(depths), 4) if depths else 0.0,
                "matched_nodes": sum(n in contained for n in nodes),
                "total_nodes": len(nodes),
            })

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
