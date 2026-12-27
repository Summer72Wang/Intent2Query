<p align="center">
  <img src="docs/static/images/banner.png" alt="Intent2Query" width="560">
</p>

<h2 align="center">Intent2Query: From Natural Language Intent to Executable Spatiotemporal Queries for Multi-Agent Trajectory Retrieval</h2>

<p align="center">
  Xia Wang, Ziyan An, Meiyi Ma, Jonathan Sprinkle<br>
  Vanderbilt University
</p>

<p align="center"><b>ICLR 2027</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.36222"><img src="https://img.shields.io/badge/arXiv-2612.36222-b31b1b.svg" alt="arXiv: 2612.36222"></a>
  <a href="https://ndot-laddms.org/"><img src="https://img.shields.io/badge/Dataset-LADDMS-0f766e.svg" alt="Dataset: LADDMS"></a>
  <a href="https://summer72wang.github.io/Intent2Query/"><img src="https://img.shields.io/badge/Project-Website-4c1d95.svg" alt="Project website"></a>
</p>

<p align="center">
  <img src="docs/static/images/overview.png" alt="Intent2Query overview: a natural-language intent is parsed with grammar-constrained decoding into a typed DSL query, validated, and executed on multi-agent trajectories" width="900">
</p>

<table align="center">
  <tr>
    <td align="center"><a href="https://summer72wang.github.io/Intent2Query/#teaser"><img src="docs/static/images/thumb_overview.jpg" alt="Play the overview video" width="270"></a><br><sub>Overview animation (30 s)</sub></td>
    <td align="center"><a href="https://summer72wang.github.io/Intent2Query/#trailer"><img src="docs/static/images/thumb_trailer.jpg" alt="Play the trailer" width="270"></a><br><sub>Trailer (30 s)</sub></td>
    <td align="center"><a href="https://summer72wang.github.io/Intent2Query/#demo"><img src="docs/static/images/thumb_demo_tour.jpg" alt="Play the demo walkthrough" width="270"></a><br><sub>Demo walkthrough (70 s)</sub></td>
  </tr>
</table>

## Overview

Retrieval of multi-agent traffic scenes from natural-language intents. A front end compiles an intent into a
program of a typed domain-specific language (DSL) with Signal Temporal Logic (STL) semantics; the executor evaluates
the program on every scene and retrieves the scenes with positive robustness, ranked by robustness.

This package contains the library, the benchmark (intents, gold programs, relevance labels), the code of every
experiment and baseline, and the per-intent results behind every result table and figure of the paper. It contains
no trajectory data.

## Quick check (about two minutes, no trajectory data, no GPU)

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt && pip install -e .
python experiments/make_tables.py      # rebuilds the result tables -> results/tables.md, results/tables.json
python experiments/make_figures.py     # redraws Figures 1-5          -> results/figures/
pytest                                 # 179 unit tests (synthetic fixtures)
```

`make_tables.py` recomputes every number of Tables 2-6, 9-12 and 17, and of the frontier LLM judge comparison
(Claude Opus 5.5 on the 30 expert-written intents Q01-Q30), from the per-intent results in `results/` (metrics,
bootstrap confidence intervals and paired differences, 10,000 resamples, seed 42).

## Contents

```
src/intent2query/        the library: DSL (dsl/), rule-based and LLM front ends (parser/), grammar-checked
                         decoding (gcd/), STL executor (execution/), scene model and segmentation (world/),
                         corpus loading (data/)
benchmark/               laddms.json (300 intents), ngsim.json (86), interaction.json (200): intent text,
                         category, difficulty, gold program, relevant scene ids
                         folds.json        the two intent folds used for baseline cutoffs and fine-tuning
                         subset_100.json   the 100 LADDMS intents on which the reported LLM-judge and
                                           bge-reranker-v2-m3 results were computed (the scripts can run all intents)
experiments/             every experiment (see "Full reproduction")
  baselines/             Few-Shot, QBE, embedders, rerankers, fine-tuning, LLM-as-Judge, NL2LTL-Rule, RefAV-style
  parsing/               the parsers of Table 2
results/                 per-intent results of every reported run (see "Results")
annotation/              the annotation tool shown in the appendix (FastAPI server and single-page UI); not needed
                         for any reported number
tests/                   unit tests
```

## Data

The trajectory corpora are not redistributed. Place them as follows (`--data-dir data` below):

```
data/
  raw_json/*.json                            LADDMS LiDAR trajectories (input of build_scenes.py)
  location_zones.pkl                         LADDMS zone polygons (crosswalk, sidewalk, pedestrian waiting area, stop bar)
  external/ngsim/ngsim_trajectories.csv      NGSIM vehicle trajectories
  external/interaction/<recording>/          an INTERACTION intersection recording (DR_USA_Intersection_EP0)
```

* **LADDMS** is a third-party LiDAR trajectory dataset (Barbour et al., 2025); it is available from its providers
  ([ndot-laddms.org](https://ndot-laddms.org/)).
* **NGSIM** (US Department of Transportation) and **INTERACTION** (Zhan et al., 2019) are public; INTERACTION
  requires accepting its license on the dataset website.

Build the scene caches:

```bash
python experiments/build_scenes.py --corpus laddms --raw data/raw_json/*.json --out data/scenes_cache.pkl
python experiments/build_scenes.py --corpus ngsim --raw data/external/ngsim --out data/cross_dataset_benchmarks/ngsim_scenes.pkl
python experiments/build_scenes.py --corpus interaction --raw data/external/interaction \
    --out data/cross_dataset_benchmarks/interaction_scenes.pkl
```

`results/scene_ids.json` lists the evaluated scenes (LADDMS 940, NGSIM 174, INTERACTION 51).

## Semantics that every component shares

* **Heading convention.** Headings are degrees clockwise from north. `intent2query.data.corpus.load_corpus`
  converts LADDMS headings, which the scene cache stores counter-clockwise from the +x axis, when a corpus is loaded.
  `yaw_rate` is positive for left (counter-clockwise) turns.
* **Duplicate tracks.** Two LADDMS tracks with the same agent id that overlap in time and stay less than 1 m apart
  (median) are one object tracked twice; `load_corpus` keeps the longer one (505 tracks dropped, 16,413 remain).
* **Observed window.** A binding is evaluated on the common observation window of its agents, so no agent is
  extrapolated before it appears or after it leaves.
* **Relations.** `ahead_of(A, B)` holds when A is in B's forward half-plane ("A is ahead of B"); `behind(A, B)`
  when A is in B's rear half-plane.
* **Until.** `L U[a,b] R` requires L to hold on at least one sample before R holds.
* **Untyped variables.** A binding of type `Any` may bind an agent of any class (used by the gold programs of
  "any agent" intents).
* **Reference labels.** `experiments/gt_specs.py` defines one rule-based filter per intent over the raw track
  signals and zone polygons (`gt_predicates.py`), independent of the DSL executor.

## Full reproduction

All commands run from the package root. Steps 2-4 need the scene caches; the runtimes are for an Apple M1 Pro laptop.

**1. Labels** (about 2 minutes). Recompute the relevance labels and compare them with `benchmark/`:

```bash
python experiments/labels_build.py --data-dir data --corpus laddms --check     # likewise ngsim, interaction
```

**2. Intent2Query** (Tables 3-6 and 10-12; LADDMS about 25 CPU-minutes per configuration):

```bash
for c in laddms ngsim interaction; do
  python experiments/i2q_run.py --data-dir data --corpus $c --front-end rule --out runs/rule
done
python experiments/i2q_run.py --data-dir data --corpus laddms --front-end gold --out runs/gold        # w/ oracle DSL
for a in no_types no_map no_pairwise no_temporal no_macros; do                                       # Table 12
  python experiments/i2q_run.py --data-dir data --corpus laddms --front-end rule --ablation $a --out runs/$a
done
python experiments/pack_results.py runs/rule results/intent2query/rule                                # likewise the others
```

**3. Baselines.**

```bash
B=experiments/baselines
python $B/prep.py --data-dir data --work work                  # features, STL signals, captions (seconds)
python $B/run_classic.py --work work --out results/baselines/rows         # Few-Shot and QBE (CPU, minutes)
python $B/run_embed.py --work work --models minilm_v1cap minilm bge_large e5_large bge_m3 qwen3_emb
python $B/run_embed.py --work work --rerank ms_marco
python $B/run_embed.py --work work --rerank bge_reranker --rerank-subset
python $B/run_finetune.py --work work
python $B/run_judge.py --work work --model mlx-community/Qwen2.5-7B-Instruct-4bit --tag qwen7b --corpus laddms --intents subset
python $B/run_judge.py --work work --model mlx-community/Qwen2.5-14B-Instruct-4bit --tag qwen14b --corpus laddms --intents subset --batch 16
#   (judges on NGSIM and INTERACTION: --corpus ngsim / interaction, all intents)
#   (all 300 LADDMS intents: omit --intents subset; about 15 h for the 14B judge on an M1 Pro laptop;
#    evaluate_scores.py and make_tables.py then report the judge over all intents)
python $B/run_judge_api.py run --work work --provider anthropic --model claude-opus-5-5 --tag opus55_expert30 \
    --qids expert30 --structured --max-tokens 256 \
    --params '{"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}' \
    --max-usd 60 --workers 4 --data-approved                  # frontier judge, Q01-Q30 (paid API, see below)
python $B/evaluate_scores.py --scores work/scores --out results/baselines/rows   # cutoffs and metrics
python $B/run_nl2ltl.py --data-dir data --out results/baselines/rows
```

The embedders, rerankers and fine-tuning run on Apple-silicon GPUs (`DEVICE = "mps"`; set `"cuda"` elsewhere);
the judges use MLX (Apple silicon). The shipped score matrices (`results/baselines/scores`) can be re-evaluated
without a GPU: `python $B/evaluate_scores.py --scores results/baselines/scores --out results/baselines/rows`.

Frontier LLM judge (Claude Opus 5.5 on the 30 expert-written LADDMS intents Q01-Q30). `run_judge_api.py` sends
each scene's full caption and the intent to the Anthropic API, one call per (intent, scene), with the caption cached
across a scene's intents. The API returns no token probabilities, so the model answers with JSON (`answer` yes/no,
`confidence` 50-100), and `p_yes` is the confidence over 100 for yes and one minus it for no. The script reads
`ANTHROPIC_API_KEY` from an env file (default `~/.config/i2q-frontier/env`) and never prints it, stops at
`--max-usd`, and resumes where it stopped. `dry-run` estimates the cost without sending anything. Commands that send
data require `--data-approved`: LADDMS captions are derived from third-party data, so obtain the data provider's
permission before sending them to an API. The reported run cost $51.43 at list prices (about 136 minutes with four
concurrent requests); its settings, token usage and run times are in
`results/baselines/api_judge/opus55_expert30/run_record.json`.

RefAV-style baseline (local LLM through [Ollama](https://ollama.com), `ollama pull qwen2.5:7b`):

```bash
R=results/baselines/refav
python $B/refav_generate.py --corpus laddms --mode initial --programs $R/programs_laddms.json
python $B/refav_execute.py --data-dir data --corpus laddms --programs $R/programs_laddms.json --field code --out $R/exec_initial_laddms.json
python $B/refav_generate.py --corpus laddms --mode repair --programs $R/programs_laddms.json --exec-initial $R/exec_initial_laddms.json
python $B/refav_execute.py --data-dir data --corpus laddms --programs $R/programs_laddms.json --field repair_code --out $R/exec_repair_laddms.json
#   NGSIM / INTERACTION: --mode initial --laddms-programs $R/programs_laddms.json, then execute, repair, execute as above
python $B/refav_score.py --refav $R --out results/baselines/rows
```

**4. Parsing (Table 2)** (Ollama with `qwen2.5:0.5b`, `qwen2.5:1.5b`, `qwen2.5:7b`):

```bash
python experiments/parsing/parse_rule_early.py --out results/parsing/rule_early.json
python experiments/parsing/parse_llm.py --config qwen2.5:1.5b+gcd --out results/parsing/qwen2.5_1.5b_gcd.json
#   configurations: qwen2.5:{0.5b,1.5b,7b}[+gcd] and fewshot30 (see the script for the 16k-context model it needs)
```

**5. Tables, figures and corpus statistics.**

```bash
python experiments/make_tables.py && python experiments/make_figures.py
python experiments/dataset_stats.py --data-dir data          # Table 1
```

## Results

| Path | Content | Used for |
|---|---|---|
| `results/intent2query/<config>/<corpus>.npz` | per intent and scene: robustness, seconds, executed program | Tables 3-6, 10-12 |
| `results/baselines/rows/<method>__<corpus>.json` | per-intent P, R, F1, nDCG@10, P@10, R@10 (set methods: retrieved scene ids) | Tables 3-5, 10, 11, 17, frontier-judge table |
| `results/baselines/scores/` | (intent x scene) scores of the embedders, rerankers, fine-tuned model and judges (Claude Opus 5.5: `p_yes`, answer and stated confidence on Q01-Q30) | input of `evaluate_scores.py` |
| `results/baselines/api_judge/opus55_expert30/run_record.json` | the Claude Opus 5.5 judge run: prompt, settings, token usage, API cost, run times | frontier-judge table |
| `results/baselines/refav/` | generated RefAV-style programs (raw responses, extracted code, repairs) and their executions | RefAV rows |
| `results/parsing/<parser>.json` | parsed program and latency per intent | Table 2 |
| `results/tables.md`, `results/figures/` | output of `make_tables.py` and `make_figures.py` | |

## Reproducibility notes

* **Determinism.** The executor and the labeler are deterministic: re-running them on the same scene caches gives
  identical scores and labels. The executor's binding budget (5 s per scene) was never reached in the shipped runs,
  so the results do not depend on machine speed. Rebuilding the NGSIM and INTERACTION caches from the raw files
  reproduces the shipped scenes (floating-point differences below 1e-14, no change in any retrieval or ranking).
* **LLM outputs.** Ollama models (parsers, RefAV-style generation) and the MLX judges are run at temperature 0 or
  read deterministically from the next-token distribution, but outputs can change with the model build and the
  hardware. The shipped outputs are the ones the tables use. RefAV-style repair prompts include the Python
  traceback, whose file paths depend on the installation.
* **GPU models.** Embedding scores computed on other hardware can differ in the last digits.
* **LLM judges.** `run_judge.py` batches the intents of a scene by token length and applies the output layer only
  at the answer position; `--legacy` uses the plain batching. The two differ only by bf16 rounding (p_yes within
  about 0.015; identical yes/no decisions on the re-checked scenes). The shipped 7B scores and the 14B scores on
  NGSIM and INTERACTION were computed with `--legacy`; the 14B LADDMS scores with `--legacy` for the first 215
  scenes and the default path for the others.
* **Frontier LLM judge.** The API accepts no temperature for Claude Opus 5.5 and does not allow its reasoning to be
  switched off (the run used adaptive thinking at low effort), so a rerun can give different answers; the shipped
  scores are one run, in which two responses that reached the 256-token limit before answering were rerun with the
  same settings. Its stated confidences take few distinct values, so many scenes tie in its ranking; ties are kept
  in scene order, as for every method, and `make_tables.py` also reports the values with ties broken at random.
* **Fine-tuned bi-encoder.** Its training pairs were drawn before the labels of 12 LADDMS and INTERACTION
  ahead/behind intents were finalized (2-4 scenes per intent); it is evaluated on the shipped labels. Retraining with
  the shipped labels can change its scores slightly.
* **Intent folds.** `benchmark/folds.json` fixes the split. It was produced by `make_folds` (in
  `experiments/baselines/common.py`) before eight gold programs received their final form; recomputing it from the
  shipped gold programs gives a different split, so use the shipped file.
* **Timing.** Latencies in Table 2 and the runtimes in Table 13 depend on the machine. The paper's values come from
  separate timing runs; `make_tables.py` reports the timings recorded in the shipped runs instead.

## Third-party material

The RefAV-style baseline follows the prompt template, code extraction and repair procedure of RefAV's released code
(Davidson et al., 2026); its API (`experiments/baselines/refav_api.py`) is our port of RefAV's atomic functions to these
corpora. Model weights are downloaded from their public repositories (Hugging Face, Ollama, MLX community).

## Citation

```bibtex
@inproceedings{wang2027intent2query,
  title     = {Intent2Query: From Natural Language Intent to Executable Spatiotemporal Queries for Multi-Agent Trajectory Retrieval},
  author    = {Wang, Xia and An, Ziyan and Ma, Meiyi and Sprinkle, Jonathan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

MIT (see `LICENSE`).
