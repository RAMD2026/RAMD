# RAMD: Reference Architecture Mapping Discovery

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20829398.svg)](https://doi.org/10.5281/zenodo.20829398)

Artifact of the ICSE 2027 paper:

> **Discovering the Relation Between Architectural Models and Reference Architectures**
> Thi Dinh Tran, Maria Teresa Rossi, Ludovico Iovino, Leonardo Mariani
> 49th IEEE/ACM International Conference on Software Engineering (ICSE 2027), Research Track

---

## Purpose

RAMD maps the components of an AADL architectural model to the components of a Reference Architecture (RA). It combines model preprocessing, retrieval of RA components and known mappings, LLM prompting, and an RA compliance-checking loop (paper, Sec. III, Fig. 2).

The artifact contains:

- the RAMD pipeline (`ramd/`) with one command per pipeline step;
- the RA compliance checker (`java/`, Eclipse Epsilon/EMF);
- the dataset: 64 AADL models, 3 RAs, ground truth and known mappings (`data/`);
- the three baselines of RQ5 (`baselines/`);
- the raw results of RQ1–RQ6 and the scripts for Fig. 4, Fig. 5 and Cliff's delta (`results/`);
- the paper (`paper/ICSE_2027.pdf`).

## Badges Claimed

- **Available**: archived on Zenodo with a DOI; open licenses (MIT code, CC BY 4.0 data).
- **Functional**: every pipeline step runs with one command; an offline smoke test checks the installation; all raw results of the paper are included and the figures and statistics are regenerated from them.
- **Reusable**: Docker image and pinned dependencies; settings in YAML (`configs/`); new RAs or models plug in through `data/` and `configs/domains/`; step-level commands (`retrieve`, `prompt`, `validate`, `--trace`) expose intermediate results.

## Provenance

- Archive (DOI): https://doi.org/10.5281/zenodo.24686271
- Source: https://github.com/RAMD2026/RAMD
- Paper: [`paper/ICSE_2027.pdf`](paper/ICSE_2027.pdf)

## Data

| Folder | Content |
|---|---|
| `data/graphs/` | AADL model graphs (components, ports, connections, containment), one JSON per RA domain |
| `data/ra/` | Per RA: structural model (`.ecore`, used by the checker), grammar (`.gramm`), textual specification (`_ra_components.txt`) |
| `data/cleaned/{iot,sdc,sp}/` | Cleaned Models with ground truth: 25 IoT, 10 Self-driving Car, 29 Smart Parking |
| `data/known_mappings/` | Labeled component-to-RA mappings (ground truth source, Known Mappings DB) |

- Source: [Mining Architectural Models in the Wild: A Curated Dataset of AADL Models](https://github.com/dinhtranthi/aadl-architectural-models-dataset) (open-source AADL models from public repositories).
- License: CC BY 4.0 ([`data/LICENSE`](data/LICENSE)).
- Ethics: no human subjects, no personal data; IRB not applicable.
- Size: about 6 MB.

---

## Setup

**Hardware.** x86_64 or arm64 CPU, 8 GB RAM, 5 GB disk. No GPU.

**Software.** Docker (recommended), or Python 3.9–3.11 and Java 8+.

**Tested.** Docker image (Debian 12, Python 3.9, OpenJDK 17) on Windows with Docker Desktop; local install (Option B) on macOS 26 with Python 3.9 and Java 8.

**Recommended.** Docker on every OS. On Windows, use Docker Desktop with Linux containers.

**Network.** Only `ramd map` and `ramd run` need internet and an OpenAI API key. All other commands run offline (outside Docker, the first run downloads the embedding model, about 90 MB).

### Option A: Docker

```bash
docker build -t ramd .
```

```bash
docker run --rm ramd
```

The second command runs the smoke test (see Usage).

### Option B: local

Java must be on `PATH` (the compliance checker runs `java`). Check with:

```bash
java -version
```

```bash
pip install -r requirements.txt
```

```bash
pip install -e .
```

The second command provides the `ramd` command. The checker is precompiled (`java/bin/`); to rebuild it: `cd java && javac -source 8 -target 8 -cp "lib/*" -d bin $(find src -name '*.java')`.

### OpenAI API key (LLM runs only)

Only `ramd map`, `ramd run` and `experiments/ra_incompatibility_test/run_experiment.py` call the LLM; they need your own OpenAI API key. All other commands, including the smoke test and the analysis of the stored results, run without a key.

Local: copy the template, then set `OPENAI_API_KEY=<key>` in `.env` (read by `ramd`):

```bash
cp .env.example .env
```

or set it for the current shell (needed for `run_experiment.py`):

```bash
export OPENAI_API_KEY=<key>
```

Docker: pass the same file to the container:

```bash
docker run --rm --env-file .env -v "$PWD/out:/ramd/out" ramd ramd map --domain iot --variant ramd-km --model An-AADL-Model-of-Smart-Home-System_smart_home_system
```

---

## Usage

### Quick start: smoke test (about 1 minute, no API key)

Run from the repository root in a bash shell (Linux, macOS):

```bash
./scripts/smoke_test.sh
```

On Windows, run it in the container with `docker run --rm ramd` (Option A).

Expected output:

```
OK    preprocess
OK    ra-db
OK    km-db
OK    retrieve
OK    prompt
OK    validate
OK    evaluate
OK    baselines

Smoke test passed.
```

Logs: `out/smoke/`.

### One command per pipeline step

`ramd <command> -h` lists the options. `--domain` is `iot`, `sdc` or `sp`. `--model` is a model file name or graph id (any unique substring). `--verbose` prints debug output.

| Step (paper) | Command | API key |
|---|---|---|
| Model Preprocessing (III-A) | `ramd preprocess --domain iot --model <M> --component <C>` | no |
| RA Embedding (III-B) | `ramd ra-db --domain iot` | no |
| Known Mappings Embedding (III-B) | `ramd km-db --domain iot --model <M>` | no |
| Component Retrieval (III-D) | `ramd retrieve --domain iot --model <M> --component <C>` | no |
| Mapping Generation prompt (III-C) | `ramd prompt --domain iot --variant ramd-km --model <M> --component <C>` | no |
| RA Compliance Validation (III-E) | `ramd validate --domain iot --model <M> --mapping ground-truth` | no |
| Full loop, one model | `ramd map --domain iot --variant ramd-km --model <M> --trace` | yes |
| Full loop, domain(s) | `ramd run --domain iot\|sdc\|sp\|all --variant ramd-km [--reps 5]` | yes |
| Accuracy, tokens, runtime | `ramd evaluate out/runs results/RQ3_known_mappings` | no |
| Baselines (RQ5) | `ramd baselines --domain all` | no |

Example on the paper's running example (Fig. 1):

```bash
M=An-AADL-Model-of-Smart-Home-System_smart_home_system
ramd preprocess --domain iot --model $M --component zigbee_device_controller
ramd retrieve   --domain iot --model $M --component zigbee_device_controller
ramd prompt     --domain iot --variant ramd-km --model $M --component zigbee_device_controller
ramd validate   --domain iot --model $M --mapping ground-truth
ramd map        --domain iot --variant ramd-km --model $M --trace
```

`ramd map` on this model: 20K–100K tokens, 0.5–2 minutes with GPT-4o-mini (depends on the number of refinement iterations). `--trace` writes one JSON line per event (candidates and choice per component, candidate mapping, reconstruction, compliance result) to `out/trace/` and prints a per-iteration summary.

With Docker:

```bash
docker run --rm --env-file .env -v "$PWD/out:/ramd/out" ramd ramd map --domain iot --variant ramd-km --model $M --trace
```

### Variants (paper configurations)

| Variant | Paper |
|---|---|
| `p-all`, `p-comp` | RQ1: all-at-once and per-component strategies |
| `ramd`, `ramd-noCC`, `ramd-noFS`, `ramd-noMR`, `ramd-noSpec` | RQ2: ablation |
| `ramd-km` | RQ3, RQ5: RAMD+KM, GPT-4o-mini |
| `ramd-km-4o` | RQ6: RAMD+KM, GPT-4o |

Settings: `configs/base.yml`, `configs/variants/<variant>.yml`, `configs/domains/<domain>.yml`.

### Reproducing the paper

Figures and statistics from the stored results (no API key):

```bash
cd results && python compute_cliffs_delta.py   # Cliff's delta -> cliffs_delta_*.csv
```

```bash
cd results/plot && python RQ2.py               # Fig. 4 (ablation) -> RQ2_ablation.pdf
```

```bash
cd results/plot && python RQ4.py               # Fig. 5 (baselines) -> RQ5.pdf
```

`compute_cliffs_delta.py` reads the per-run accuracies in `results/RA Component mapping - statistical_analysis.csv`.

Stored results of each RQ: `results/RQ1_strategy`, `RQ2_ablation`, `RQ3_known_mappings`, `RQ4_complexity`, `RQ5_baselines`, `RQ6_model_capacity`. Summary table:

```bash
ramd evaluate results/RQ1_strategy results/RQ2_ablation results/RQ3_known_mappings results/RQ6_model_capacity
```

New runs (API key): `ramd run --domain all --variant <v> --reps 5` per variant and `ramd baselines --domain all`, then `ramd evaluate out/runs`. One repetition of `ramd-km` on all 64 models takes about 3M tokens and 2 hours with GPT-4o-mini; the paper uses 5 repetitions (`--reps 5`, about 15M tokens and 10 hours sequentially, less with `--parallel`). LLM outputs are not deterministic; results vary slightly between runs.

RQ4 (complexity correlation): see [`results/RQ4_complexity/README.md`](results/RQ4_complexity/README.md).

---

## Repository Structure

```
RAMD/
├── ramd/                 # Pipeline and `ramd` CLI
├── configs/              # base.yml, domains/, variants/
├── data/                 # graphs, RAs, Cleaned Models, known mappings (CC BY 4.0)
├── java/                 # RA compliance checker (Epsilon EVL on EMF); third-party JARs in java/lib/
├── baselines/            # TF-IDF, sentence-embedding and structural baselines
├── results/              # Raw results RQ1–RQ6, Fig. 4/5 scripts, Cliff's delta
├── experiments/ra_incompatibility_test/  # Models paired with an incompatible RA (Sec. VI)
├── prompt_examples/      # Example prompts (P_all, P_comp)
├── scripts/smoke_test.sh # Offline installation check
├── paper/ICSE_2027.pdf
└── Dockerfile, requirements.txt, pyproject.toml
```

Generated files go to `out/` (git-ignored).

## Data Format

Cleaned Model (`data/cleaned/<domain>/*.json`):

```json
{
  "graph_id": "<AADL model>.aaxl2",
  "ra_reference": {
    "name": "<RA name>",
    "components": [{"id": "comp.gateway", "name": "Gateway", "mandatory": true, "parent_id": null, "...": "..."}],
    "connectors": [{"id": "conn.x-y", "source": "comp.x", "target": "comp.y", "bidirectional": false}]
  },
  "nodes": [{
    "id": "comp_main_controller", "name": "MAIN_CONTROLLER", "category": "process",
    "classifier": "...", "ports": ["..."],
    "ra_mappings": [{"ra_name": "IoTIM", "ra_id": "comp.iotim", "confidence": 1, "...": "..."}]
  }],
  "edges": [{"source": "comp_a", "target": "comp_b", "type": "connection", "src_port": "...", "dst_port": "..."}],
  "meta": {"source_graphs_file": "...", "source_ra_grammar": "...", "source_mapping_labels": "..."}
}
```

`nodes[].ra_mappings` is the ground truth (a component may have several correct RA components).

## Output Format

One JSON per model and repetition in `out/runs/<domain>/<variant>/thread<N>/`:

```json
{
  "graph_id": "...",
  "predicted_mapping": {"<component>": "<RA component>"},
  "avg_score": 0.85,
  "per_node_scores": {"<component>": 1.0},
  "check_constraints_log": "...",
  "total_llm_cost": 21886,
  "execution_time_seconds": 34.7,
  "config": {"...": "..."}
}
```

`avg_score` is the model accuracy; `total_llm_cost` is the token count. `summary_all_threads.json` holds macro/micro accuracy over all models.

## Additional Experiment

[`experiments/ra_incompatibility_test/`](experiments/ra_incompatibility_test/): IoT models paired with the Smart Parking RA (Sec. VI). Results: [`REPORT.md`](experiments/ra_incompatibility_test/REPORT.md).

```bash
python experiments/ra_incompatibility_test/build_mismatched_inputs.py
python experiments/ra_incompatibility_test/run_experiment.py        # API key
python experiments/ra_incompatibility_test/analyze_incompatibility.py
```

---

## Citation

```bibtex
@inproceedings{tran2027ramd,
  title     = {Discovering the Relation Between Architectural Models and Reference Architectures},
  author    = {Tran, Thi Dinh and Rossi, Maria Teresa and Iovino, Ludovico and Mariani, Leonardo},
  booktitle = {Proceedings of the 49th IEEE/ACM International Conference on Software Engineering (ICSE)},
  year      = {2027}
}
```

Machine-readable: [`CITATION.cff`](CITATION.cff).

## License

- Code: [MIT](LICENSE).
- Data (`data/`): [CC BY 4.0](data/LICENSE).
- Third-party JARs (`java/lib/`): EPL-2.0 and BSD-3-Clause, see [`java/lib/THIRD_PARTY.md`](java/lib/THIRD_PARTY.md).
