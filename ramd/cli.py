"""RAMD command line: one subcommand per pipeline step (run `ramd <command> -h`)."""
import argparse
import glob
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional

from .config_utils import DOMAINS, REPO_ROOT, list_variants, load_domain_config, load_ra_descriptions, load_run_config
from .env import load_dotenv
from .graph_utils import (build_neighbors, get_graph_edges, get_graph_nodes, get_ra_components, get_ra_edge_set,
                          load_mapping_file)
from .log import set_verbose
from .text_utils import normalize_name

DEFAULT_VARIANT = "ramd-km"
BASELINES = ["tfidf_lexical_matching", "sentence_embedding_matching", "structural_matching"]


# ---------- helpers ----------

def die(msg: str) -> None:
    sys.exit(f"error: {msg}")


def cleaned_files(domain: str) -> List[str]:
    return sorted(glob.glob(os.path.join(load_domain_config(domain)["data"]["input_folder"], "*.json")))


def pick_model(domain: str, pattern: str) -> str:
    """Path of the single cleaned model whose file name or graph id contains `pattern`."""
    files = cleaned_files(domain)
    hits = [p for p in files if pattern in os.path.basename(p) or pattern in load_mapping_file(p)["graph_id"]]
    if len(hits) == 1:
        return hits[0]
    names = "\n  ".join(load_mapping_file(p)["graph_id"] for p in (hits or files))
    die(f"--model '{pattern}' matches {len(hits)} models in '{domain}'. "
        f"{'Matches' if hits else 'Available models'}:\n  {names}")


def pick_node(nodes, component: str):
    want = normalize_name(component)
    hits = [n for n in nodes if normalize_name(n.name) == want or n.id == component]
    if len(hits) != 1:
        die(f"--component '{component}' not found. Components: {', '.join(sorted(n.name for n in nodes))}")
    return hits[0]


def semantic_model(cfg):
    from .semantic_utils import load_semantic_model
    return load_semantic_model(cfg["mapping"]["semantic_model_name"])


def km_index(cfg, ra_components):
    from .semantic_utils import preprocess_mapping_knowledge_csv
    return preprocess_mapping_knowledge_csv(cfg["mapping"]["mapping_knowledge_csv_path"], ra_components, semantic_model(cfg))


def ra_descriptions(cfg) -> Dict[str, str]:
    return load_ra_descriptions(cfg["data"]["ra_description_file"]) if cfg["mapping"]["use_ra_descriptions"] else {}


def ra_candidates(cfg, data, node, kmi=None):
    """RA candidates for a node, exactly as in run_option2_mapping."""
    from .semantic_utils import select_top_k_ra_for_node, select_top_k_ra_for_node_with_mapping_knowledge
    m, comps = cfg["mapping"], get_ra_components(data)
    if not m["use_semantic_filter"]:
        return comps
    if kmi is not None:
        return select_top_k_ra_for_node_with_mapping_knowledge(
            node=node, graph_id=data["graph_id"], ra_components=comps, ra_descriptions=ra_descriptions(cfg),
            use_descriptions=m["use_ra_descriptions"], model=semantic_model(cfg), top_k=m["semantic_top_k"],
            mapping_knowledge_index=kmi, mapping_knowledge_top_k=m["mapping_knowledge_top_k"],
            mapping_knowledge_weight=m["mapping_knowledge_weight"])
    return select_top_k_ra_for_node(normalize_name(node.name), comps, ra_descriptions(cfg),
                                    m["use_ra_descriptions"], semantic_model(cfg), m["semantic_top_k"])


def table(rows: List[List[object]], header: List[str]) -> None:
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(header)]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))


# ---------- commands ----------

def cmd_preprocess(a):
    from .preprocess import preprocess_domain
    out = a.out or os.path.join("out", "cleaned", a.domain)
    model = load_mapping_file(pick_model(a.domain, a.model))["graph_id"] if a.model else None
    paths = preprocess_domain(a.domain, out, model)
    print(f"Wrote {len(paths)} Cleaned Model file(s) to {out}/")
    if not a.component:
        return
    if len(paths) != 1:
        die("--component needs --model")
    data = load_mapping_file(paths[0])
    node = pick_node(get_graph_nodes(data), a.component)
    raw = next(n for n in data["nodes"] if n["id"] == node.id)
    names = {n["id"]: n["name"] for n in data["nodes"]}
    conns = [f'{names[e["source"]]}.{e["src_port"]} -> {names[e["target"]]}.{e["dst_port"]}'
             for e in data["edges"] if node.id in (e["source"], e["target"])]
    print(json.dumps({"name": raw["name"], "category": raw["category"], "classifier": raw["classifier"],
                      "features": raw["ports"], "connections": conns,
                      "ground_truth": sorted({m["ra_name"] for m in raw["ra_mappings"]})}, indent=2))


def cmd_ra_db(a):
    from .semantic_utils import _build_ra_text
    cfg = load_run_config(a.domain, a.variant)
    comps = get_ra_components(load_mapping_file(cleaned_files(a.domain)[0]))
    texts = [_build_ra_text(c, ra_descriptions(cfg), cfg["mapping"]["use_ra_descriptions"]) for c in comps]
    table([[c.name, t if len(t) <= 90 else t[:87] + "..."] for c, t in zip(comps, texts)], ["RA component", "embedded text"])
    emb = semantic_model(cfg).encode(texts, convert_to_numpy=True)
    print(f"\nRA DB: {len(comps)} components, embeddings {emb.shape[0]} x {emb.shape[1]} "
          f"({cfg['mapping']['semantic_model_name']})")


def cmd_km_db(a):
    from .semantic_utils import normalize_model_id
    cfg = load_run_config(a.domain, a.variant)
    comps = get_ra_components(load_mapping_file(cleaned_files(a.domain)[0]))
    kmi = km_index(cfg, comps)
    recs = kmi.records
    print(f"Known Mappings DB: {len(recs)} records from {len({normalize_model_id(r.aadl_model) for r in recs})} models, "
          f"embeddings {kmi.embeddings.shape[0]} x {kmi.embeddings.shape[1]}")
    print(f"Source: {cfg['mapping']['mapping_knowledge_csv_path']}\n")
    if a.model:
        gid = load_mapping_file(pick_model(a.domain, a.model))["graph_id"]
        mine = [r for r in recs if normalize_model_id(r.aadl_model) == normalize_model_id(gid)]
        print(f"Excluded when mapping {gid}: {len(mine)} records (leave-one-out), usable: {len(recs) - len(mine)}\n")
        recs = mine
    table([[r.component_name, "/".join(r.ra_component_names), r.aadl_model] for r in recs[: a.limit]],
          ["component", "RA component(s)", "model"])


def cmd_retrieve(a):
    from .semantic_utils import explain_ra_candidates
    cfg = load_run_config(a.domain, a.variant)
    m = cfg["mapping"]
    data = load_mapping_file(pick_model(a.domain, a.model))
    node = pick_node(get_graph_nodes(data), a.component)
    comps = get_ra_components(data)
    if not m["use_semantic_filter"]:
        print(f"Variant '{a.variant}' does not use Component Retrieval: all {len(comps)} RA components are candidates.")
        print(", ".join(c.name for c in comps))
        return
    kmi = km_index(cfg, comps)
    info = explain_ra_candidates(node, data["graph_id"], comps, ra_descriptions(cfg), m["use_ra_descriptions"],
                                 semantic_model(cfg), m["semantic_top_k"], kmi, m["mapping_knowledge_top_k"],
                                 m["mapping_knowledge_weight"])
    used = [c.name for c in ra_candidates(cfg, data, node, kmi)]
    assert used == info["top_k"], (used, info["top_k"])
    w = m["mapping_knowledge_weight"]
    print(f"Component: {node.name} (query text: '{info['query']}')  |  k={m['semantic_top_k']}, "
          f"score = {1 - w:.1f}*RA_DB + {w:.1f}*KM_DB\n")
    rows = sorted(info["rows"], key=lambda r: r["score"], reverse=True)
    table([[("*" if r["ra"] in used else " "), r["ra"], f'{r["ra_db"]:.3f}', f'{r["km_db"]:.3f}', f'{r["score"]:.3f}']
           for r in rows], ["top-k", "RA component", "RA DB", "KM DB", "score"])
    if info["km_hits"]:
        print(f"\nKnown Mappings DB hits (top {m['mapping_knowledge_top_k']}, "
              f"{info.get('excluded_records', 0)} records of this model excluded):")
        table([[h["component"], "/".join(h["ra"]), f'{h["similarity"]:.3f}', h["model"]] for h in info["km_hits"]],
              ["component", "RA component(s)", "similarity", "model"])
    print(f"\nTop-{len(used)} RA candidates passed to the prompt: {', '.join(used)}")


def cmd_prompt(a):
    from pathlib import Path
    from .prompts import SYSTEM_PROMPT_OPTION1, SYSTEM_PROMPT_OPTION2, build_option1_prompt, build_option2_prompt_for_node
    cfg = load_run_config(a.domain, a.variant)
    m = cfg["mapping"]
    data = load_mapping_file(pick_model(a.domain, a.model))
    nodes, edges = get_graph_nodes(data), get_graph_edges(data)
    common = dict(graph_id=data["graph_id"], ra_edges=get_ra_edge_set(data), use_ra_descriptions=m["use_ra_descriptions"],
                  use_ra_structural_info=m["use_ra_structural_info"], ra_descriptions=ra_descriptions(cfg),
                  ra_domain=Path(cfg["data"]["ra_ecore_file"]).stem, fewshot_learning=m["fewshot_learning"])
    if m["option"] == 1:
        system, user = SYSTEM_PROMPT_OPTION1, build_option1_prompt(nodes=nodes, edges=edges,
                                                                   ra_components=get_ra_components(data), **common)
        title = "P_all prompt (whole model)"
    else:
        if not a.component:
            die(f"variant '{a.variant}' uses P_comp: add --component (one of: {', '.join(n.name for n in nodes)})")
        node = pick_node(nodes, a.component)
        kmi = km_index(cfg, get_ra_components(data)) if m["use_semantic_filter"] else None
        by_id = {n.id: n for n in nodes}
        nbrs = [by_id[i] for i in build_neighbors(edges).get(node.id, []) if i in by_id]
        system = SYSTEM_PROMPT_OPTION2
        user = build_option2_prompt_for_node(node=node, neighbor_nodes=nbrs,
                                             ra_components=ra_candidates(cfg, data, node, kmi), **common)
        title = f"P_comp prompt for component '{node.name}'"
    print(f"===== {title}, first iteration (no violation feedback yet) =====")
    if a.system:
        print("----- system -----\n" + system + "\n----- user -----")
    print(user)


def ground_truth_mapping(data) -> Dict[str, Optional[str]]:
    return {n["id"]: (n["ra_mappings"][0]["ra_id"] if n["ra_mappings"] else None) for n in data["nodes"]}


def mapping_from_file(path: str, data) -> Dict[str, Optional[str]]:
    """JSON {component name or id: RA component name or id} -> {node id: RA id}."""
    given = json.load(open(path, encoding="utf-8"))
    by_name = {normalize_name(n["name"]): n["id"] for n in data["nodes"]}
    ids = {n["id"] for n in data["nodes"]}
    ra = {c["id"]: c["id"] for c in data["ra_reference"]["components"]}
    ra.update({normalize_name(c["name"]): c["id"] for c in data["ra_reference"]["components"]})
    out = {}
    for k, v in given.items():
        nid = k if k in ids else by_name.get(normalize_name(k))
        rid = ra.get(v) or ra.get(normalize_name(v or ""))
        if nid is None or rid is None:
            die(f"cannot resolve '{k}': '{v}' (unknown component or RA component)")
        out[nid] = rid
    missing = sorted(n["name"] for n in data["nodes"] if n["id"] not in out)
    if missing:
        die(f"mapping has no RA component for: {', '.join(missing)}")
    return out


def cmd_validate(a):
    from .mapping_core import check_constraints, write_mapping_model
    data = load_mapping_file(pick_model(a.domain, a.model))
    ecore = load_domain_config(a.domain)["data"]["ra_ecore_file"]
    mapping = ground_truth_mapping(data) if a.mapping == "ground-truth" else mapping_from_file(a.mapping, data)
    names = {n["id"]: n["name"] for n in data["nodes"]}
    ra_names = {c["id"]: c["name"] for c in data["ra_reference"]["components"]}
    if a.mapping == "ground-truth":
        print("Ground truth mapping (first label of each component):")
    table([[names[k], ra_names.get(v, v)] for k, v in mapping.items()], ["component", "RA component"])
    path = write_mapping_model("validate", mapping, get_ra_components(data), ecore, data["graph_id"])
    ok, log = check_constraints(path, ecore)
    print(f"\nWeaving model: {os.path.relpath(path)}")
    print("Result: COMPLIANT (no violations)" if ok else f"Result: NOT COMPLIANT\n{log}")


def summarize_trace(path: str) -> None:
    events = [json.loads(l) for l in open(path, encoding="utf-8")]
    rows, prev = [], None
    for it in sorted({e["iteration"] for e in events}):
        ev = [e for e in events if e["iteration"] == it]
        gen = next((e for e in ev if e["event"] == "generation"), None)
        rec = next((e for e in ev if e["event"] == "reconstruction"), None)
        chk = next((e for e in ev if e["event"] == "check"), None)
        cur = (rec or {}).get("mapping") or (gen or {}).get("mapping") or {}
        changed = "-" if prev is None else sum(cur.get(k) != prev.get(k) for k in cur)
        prev = cur
        if chk is None:
            status = "not checked"
        elif chk["compliant"] is None:
            status = chk["violations"]
        else:
            status = "compliant" if chk["compliant"] else (chk["violations"].splitlines() or ["violations"])[0]
        rows.append([it, changed, "yes" if rec else "", status[:70]])
    table(rows, ["iteration", "changed", "reconstruction", "RA compliance"])
    print(f"Full trace: {os.path.relpath(path)}")


def show_map_result(domain: str, variant: str, path: str, folder: str, trace: bool) -> None:
    stem = os.path.splitext(os.path.basename(path))[0]
    res = sorted(glob.glob(os.path.join(folder, "thread1", f"{stem}__*.json")))[0]
    r = json.load(open(res))
    data = load_mapping_file(path)
    gt = {normalize_name(n["name"]): sorted({m["ra_name"] for m in n["ra_mappings"]}) for n in data["nodes"]}
    print(f"\n===== {data['graph_id']} | {domain} | {variant} =====")
    table([[k, v or "-", "/".join(gt.get(k, [])), "ok" if r["per_node_scores"].get(k, 0) > 0 else "x"]
           for k, v in r["predicted_mapping"].items()], ["component", "predicted RA", "ground truth", ""])
    print(f"\nAccuracy {r['avg_score']:.3f} | tokens {r['total_llm_cost']} | runtime {r['execution_time_seconds']:.1f}s")
    print("RA compliance: " + ("compliant" if "satisfied" in (r["check_constraints_log"] or "")
                               else (r["check_constraints_log"] or "not checked")))
    print(f"Result file: {os.path.relpath(res)}")
    if trace:
        print()
        summarize_trace(os.path.join("out", "trace", domain, variant, f"{stem}__thread1.jsonl"))


def cmd_map(a):
    from .main import run_pipeline
    path = pick_model(a.domain, a.model)
    folder = run_pipeline(a.domain, a.variant, reps=1, model=os.path.basename(path),
                          out=os.path.join("out", "map"), trace=a.trace)
    show_map_result(a.domain, a.variant, path, folder, a.trace)


def run_stats(folder: str) -> Optional[List[object]]:
    files = [p for p in glob.glob(os.path.join(folder, "thread*", "*.json"))
             if not os.path.basename(p).startswith("summary")]
    rs = [r for r in (json.load(open(p)) for p in files) if isinstance(r, dict) and "per_node_scores" in r]
    if not rs:
        return None
    nodes = sum(len(r["per_node_scores"]) for r in rs)
    n = len(rs)
    return [folder, len({os.path.basename(os.path.dirname(p)) for p in files}), len({r["file"] for r in rs}),
            f"{100 * sum(r['avg_score'] for r in rs) / n:.1f}", f"{100 * sum(r['total_score'] for r in rs) / nodes:.1f}",
            f"{sum(r['total_llm_cost'] for r in rs) / n / 1000:.1f}K", f"{sum(r['execution_time_seconds'] for r in rs) / n:.1f}s"]


def cmd_evaluate(a):
    folders = []
    for p in a.runs:
        folders += sorted({os.path.dirname(os.path.dirname(f)) for f in glob.glob(os.path.join(p, "**", "thread*", "*.json"),
                                                                                 recursive=True)})
    rows = [s for s in (run_stats(f) for f in folders) if s]
    if not rows:
        die("no run results (thread*/ *.json) found under: " + ", ".join(a.runs))
    table(rows, ["run", "reps", "models", "macro acc %", "micro acc %", "tokens/model", "time/model"])


def cmd_run(a):
    from .main import run_pipeline
    folders = [run_pipeline(d, a.variant, reps=a.reps or 0, parallel=a.parallel, model=a.model or "", trace=a.trace)
               for d in (DOMAINS if a.domain == "all" else [a.domain])]
    print()
    table([s for s in (run_stats(f) for f in folders) if s],
          ["run", "reps", "models", "macro acc %", "micro acc %", "tokens/model", "time/model"])


def cmd_baselines(a):
    rows = []
    for d in (DOMAINS if a.domain == "all" else [a.domain]):
        for m in (BASELINES if a.method == "all" else [a.method]):
            print(f"[{d}] {m} ...", flush=True)
            out = os.path.join("out", "baselines", d, m)
            subprocess.run([sys.executable, os.path.join("baselines", f"{m}.py"), "--domain", d, "--out", out],
                           check=True, stdout=None if a.verbose else subprocess.DEVNULL)
            s = json.load(open(glob.glob(os.path.join(out, "summary*.json"))[0]))
            macro = s.get("mean_accuracy_per_model", s.get("mean_of_model_average_scores", s.get("mean_of_model_accuracies")))
            micro = s.get("overall_accuracy_micro", s.get("dataset_average_score", s.get("dataset_average_accuracy")))
            rows.append([d, m, f"{100 * macro:.1f}", f"{100 * micro:.1f}", out])
    print()
    table(rows, ["domain", "baseline", "macro acc %", "micro acc %", "output"])


# ---------- parser ----------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ramd", description="RAMD: Reference Architecture Mapping Discovery.")
    ap.add_argument("--verbose", action="store_true", help="Print debug output.")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    def add(name, fn, help_, domain="one", model=False, variant=False, component=False):
        p = sub.add_parser(name, help=help_, description=help_)
        if domain == "one":
            p.add_argument("--domain", required=True, choices=DOMAINS)
        elif domain == "all":
            p.add_argument("--domain", required=True, choices=DOMAINS + ["all"])
        if model:
            p.add_argument("--model", required=model == "required", help="Model file name or graph id (substring).")
        if variant:
            p.add_argument("--variant", default=DEFAULT_VARIANT if variant == "default" else None,
                           required=variant == "required", choices=list_variants())
        if component:
            p.add_argument("--component", required=component == "required", help="AADL component name.")
        p.set_defaults(fn=fn)
        return p

    p = add("preprocess", cmd_preprocess, "Model Preprocessing: AADL graphs -> Cleaned Model JSON.",
            model=True, component=True)
    p.add_argument("--out", help="Output folder (default: out/cleaned/<domain>).")
    add("ra-db", cmd_ra_db, "RA Embedding: text embedded for each RA component.", variant="default")
    p = add("km-db", cmd_km_db, "Known Mappings Embedding: records of the Known Mappings DB.", model=True, variant="default")
    p.add_argument("--limit", type=int, default=15, help="Records to list (default 15).")
    add("retrieve", cmd_retrieve, "Component Retrieval: top-k RA candidates for one component.",
        model="required", variant="default", component="required")
    p = add("prompt", cmd_prompt, "Mapping Generation prompt (no LLM call).", model="required", variant="required",
            component=True)
    p.add_argument("--system", action="store_true", help="Also print the system prompt.")
    p = add("validate", cmd_validate, "RA Compliance Validation of a mapping with the Java checker.", model="required")
    p.add_argument("--mapping", required=True, help="'ground-truth' or a JSON file {component: RA component}.")
    p = add("map", cmd_map, "Full RAMD loop on one model (needs OPENAI_API_KEY).", model="required", variant="required")
    p.add_argument("--trace", action="store_true", help="Record and summarize every iteration.")
    p = add("run", cmd_run, "RAMD on a whole domain or all domains (needs OPENAI_API_KEY).", domain="all",
            model=True, variant="required")
    p.add_argument("--reps", type=int, help="Repetitions (default 1; the paper uses 5).")
    p.add_argument("--parallel", action="store_true", help="Run repetitions in parallel.")
    p.add_argument("--trace", action="store_true", help="Record every iteration in out/trace/.")
    p = sub.add_parser("evaluate", help="Accuracy, tokens and runtime of run folders.",
                       description="Accuracy, tokens and runtime of run folders (out/runs/... or results/...).")
    p.add_argument("runs", nargs="+", help="Run folder(s); searched recursively.")
    p.set_defaults(fn=cmd_evaluate)
    p = add("baselines", cmd_baselines, "TF-IDF, sentence-embedding and structural baselines.", domain="all")
    p.add_argument("--method", default="all", choices=BASELINES + ["all"])
    return ap


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    set_verbose(args.verbose)
    os.chdir(REPO_ROOT)
    load_dotenv()
    args.fn(args)


if __name__ == "__main__":
    main()
