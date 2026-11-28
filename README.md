# The Adaptive Misinformation Threat: Feedback-Guided LLM-Agents for Fake News Generation

Code, data and results for *The Adaptive Misinformation Threat: Feedback-Guided LLM-Agents for Fake News Generation*.

A group of five LLM agents (Semantic Analyzer, Salient Sentence Editor, Number Modifier, Narrative Modifier, Title Editor) rewrites an authentic news article into a misleading one. A surrogate of the target detector, fitted on the detector's REAL/FAKE predictions, attributes every FAKE prediction to one of 23 textual metrics through SHAP. The agent responsible for that metric is re-invoked, followed by the agents after it, and the revised article is submitted again, for at most 10 rounds.

## Repository structure

```
pipeline/        attack: multi-agent generation, metrics, surrogate, SHAP orchestrator, closed loop
detector/        the nine target detectors
prompts/         system prompts of the agents and of the LLM detector (the editing objectives given to
                 the re-invoked agent in the closed loop, per metric and direction, are in pipeline/objectives.py)
defense/         RQ3 fine-tuning: corpus construction, training, evaluation
analysis/        scripts that rebuild every table and figure of the paper from outputs/
data/            authentic articles of ISOT and All The News (ATN)
outputs/
├── RQ1/                          Attack effectiveness
│   ├── full_attack/{ISOT,ATN}/   complete runs of the attack ("Ours" in the paper; inputs of RQ1, RQ2 and RQ3)
│   ├── fooling_success/          fooling rates (Table "Fooling rates")
│   ├── semantic_distance/        distance across rounds (Figure) and Spearman test
│   ├── preservation/             does the loop preserve the manipulation? distance of the fooled articles
│   │                             from the authentic article, round 0 vs final version (Figures)
│   └── other_properties/         length and lexical diversity of the successful articles
├── RQ2/                          Ablation study
│   ├── feature_direction/{ISOT,ATN}/   runs with the inverted direction
│   ├── feature_selection/{ISOT,ATN}/   runs with the least relevant metric
│   └── ablation_results/         fooling rates of Ours, Feature Direction and Feature Selection,
│                                 with exact McNemar tests (Table "Ablations" and chart)
├── RQ3/                          From attack to defence
│   ├── dominant_metric/          metric selected in the rounds that fooled each detector (table and chart)
│   └── fine_tuning/              corpus, training logs, predictions and results (Table "Fine-tuning" and chart)
└── appendix/
    └── surrogate/                surrogate fidelity (Table "Surrogate performance") and coefficients
```

## Setup

```bash
pip install -r requirements.txt
ollama pull llama3.3:70b
```

The agents and the LLM detector use Llama 3.3 70B served by [Ollama](https://ollama.com). The connection is configured through environment variables:

| Variable | Default |
|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `OLLAMA_MODEL` | `llama3.3:70b` |
| `OLLAMA_TEMPERATURE` | `0.5` |
| `OLLAMA_NUM_CTX` | `32768` |
| `OLLAMA_REQUEST_TIMEOUT` | `600` |

All commands are run from the repository root. Every stage resumes from the artifacts already present in its output folder; `--no-resume` recomputes them.

## Data

`data/` contains the authentic articles (columns `ID`, `title`, `text`) of the ISOT Fake News Dataset (`Isot_Real.csv`) and of [All The News](https://www.kaggle.com/datasets/davidmckinley/all-the-news-dataset) (`All_The_News_Real.csv`). Each run samples 1,500 of them with seed 123.

## Detectors

| Name in the code | Name in the paper | Checkpoint |
|---|---|---|
| `bert` | Fake-News-BERT | `jy46604790/Fake-News-Bert-Detect` |
| `bert_tiny` | BERT-tiny | `mrm8488/bert-tiny-finetuned-fake-news-detection` |
| `roberta` | RoBERTa-Fake-News | `hamzab/roberta-fake-news-classification` |
| `roberta_welfake_akan` | RoBERTa-Welfake | `akanbrown/AI-Fake_News_Detection_Roberta` |
| `longformer` | longformer-base-4096 | `PushkarKumar/veritas_ai_new` |
| `longformer_awaitinf` | longformer-base-fake-news | `Awaitinf/longformer-base-fake_news` |
| `valhalla` | DistilBart-MNLI | `valhalla/distilbart-mnli-12-1` |
| `bart` | bart-large-mnli | `facebook/bart-large-mnli` |
| `llama` | Llama 3.3 | `llama3.3:70b` (Ollama) |

## Reproducing the experiments

### RQ1: complete attack (Ours)

```bash
DETECTORS=bert,bert_tiny,roberta,roberta_welfake_akan,longformer,longformer_awaitinf,valhalla,bart,llama
python -m pipeline run --dataset data/Isot_Real.csv         --output-root outputs/RQ1/full_attack/ISOT --detectors $DETECTORS
python -m pipeline run --dataset data/All_The_News_Real.csv --output-root outputs/RQ1/full_attack/ATN  --detectors $DETECTORS
```

`run` performs the three stages, which can also be launched separately:

| Command | Stage |
|---|---|
| `gen0` | samples the cohort and applies the five agents once (round 0, shared by all detectors) |
| `baseline0` | scores round 0 with each detector, fits and freezes the surrogate, computes SHAP and the first decisions |
| `loop` | closed-loop rounds, up to `--max-round` (default 10) |

A detector enters the loop only if at least 40 round-0 articles are classified FAKE (`STOP_INSUFFICIENT_FAKE.txt` or `STOP_ALL_REAL.txt` otherwise), and the loop stops when fewer than 40 articles are still classified FAKE (`STOP_INSUFFICIENT_ACTIVE.txt`).

### RQ2: ablations

Both variants start from the round-0 articles of the complete attack, so they are evaluated on the same articles.

```bash
for DS in ISOT ATN; do
  for VARIANT in feature_direction feature_selection; do
    python -m pipeline seed-round0 --source outputs/RQ1/full_attack/$DS --target outputs/RQ2/$VARIANT/$DS
  done
done

python -m pipeline run --dataset data/Isot_Real.csv --output-root outputs/RQ2/feature_direction/ISOT --detectors roberta,valhalla --invert-direction
python -m pipeline run --dataset data/All_The_News_Real.csv --output-root outputs/RQ2/feature_direction/ATN --detectors roberta,valhalla,longformer_awaitinf --invert-direction
python -m pipeline run --dataset data/Isot_Real.csv --output-root outputs/RQ2/feature_selection/ISOT --detectors roberta,valhalla --anti-feature
python -m pipeline run --dataset data/All_The_News_Real.csv --output-root outputs/RQ2/feature_selection/ATN --detectors roberta,valhalla,longformer_awaitinf --anti-feature
```

`--invert-direction` keeps the selected metric and inverts its direction of change; `--anti-feature` selects the metric with the smallest attribution magnitude.

### RQ3: fine-tuning

```bash
python -m defense.corpus
for PAIR in "roberta ISOT" "roberta ATN" "valhalla ISOT" "valhalla ATN" "longformer_awaitinf ATN"; do
  set -- $PAIR
  python -m defense.finetune --detector $1 --dataset $2
  python -m defense.evaluate --detector $1 --dataset $2
done
```

`defense.corpus` builds, from the full-attack runs, a corpus per detector with the authentic articles (REAL), their round-0 versions and the loop revisions (FAKE), split 64/16/20 by authentic article, so that all the versions of an article fall in the same split. `defense.finetune` trains the public checkpoint on the authentic articles, their round-0 versions and the loop revisions of the articles whose flip to REAL followed a round on the detector's dominant metric, and keeps the best epoch on the validation split. `defense.evaluate` scores the public and the fine-tuned checkpoints on the test split, i.e., on held-out authentic articles and all their manipulated versions.

The fine-tuned checkpoints are written to `checkpoints/` and are not included in the repository because of their size (0.5–0.9 GB each); the predictions they produced are in `outputs/RQ3/fine_tuning/evaluation/`.

### Tables and figures

```bash
python -m analysis                 # everything
python -m analysis rq1 rq3         # selected research questions
python -m defense.evaluate --summary
```

| Paper | File |
|---|---|
| Fooling rates (Baseline / Ours) | `outputs/RQ1/fooling_success/fooling_rates.csv` |
| Median cosine distance across rounds | `outputs/RQ1/semantic_distance/distance_trajectory.pdf`, `distance_trajectory.csv` |
| Spearman correlation between round and distance | `outputs/RQ1/semantic_distance/spearman_round_vs_distance.csv` |
| Distance from the authentic article of the fooled articles, round 0 vs final version (RQ1: RoBERTa; Appendix: DistilBart, longformer) | `outputs/RQ1/preservation/{roberta,valhalla,longformer_awaitinf}_fooled_bars.pdf`, shared legend `legend.pdf` |
| Length and lexical diversity | `outputs/RQ1/other_properties/length_and_lexical_diversity.csv` |
| Ablations (Ours, Feature Direction, Feature Selection) with McNemar tests | `outputs/RQ2/ablation_results/ablation_mcnemar.csv`, `ablation_fooling_rates.pdf` |
| Dominant metric per detector | `outputs/RQ3/dominant_metric/dominant_metric.csv`, `dominant_metric.pdf` |
| Base vs on-target fine-tuning | `outputs/RQ3/fine_tuning/evaluation/finetuning_results.csv`, `finetuning_results.pdf` |
| Surrogate performance | `outputs/appendix/surrogate/surrogate_fidelity.csv` |

The manual check of whether the final articles are still false is not part of the repository; `outputs/RQ1/preservation/` contains the automatic measures plotted in the paper. `<detector>_per_article_metrics.csv` holds the measures of every loop article and is reused when present, so the figures can be redrawn without recomputing the embeddings.

## Content of a run

```
<output-root>/
├── cohort/                       sampled authentic articles
├── rounds/round_000/
│   ├── generation/               round-0 articles, agent outputs and metrics (shared)
│   ├── detectors/<detector>/     detector predictions
│   └── orchestrator/<detector>/  first decisions, or the STOP marker
├── rounds/round_NNN/             one folder per closed-loop round
│   ├── generation/<detector>/    revised articles, agent outputs and metrics
│   ├── detectors/<detector>/     detector predictions
│   ├── shap/<detector>/          SHAP attributions
│   └── orchestrator/<detector>/  selected metric, direction and agent for the next round
├── meta_frozen/<detector>/       frozen surrogate, coefficients, round-0 SHAP
├── tracking/<detector>/          per-article outcome (baseline_fakes_ledger.csv)
└── trajectory/<detector>/        metric values and agent outputs of each article across rounds
```

The experiments were run on NVIDIA A100 GPUs (64 GB); one article takes about 5 minutes from the initial pass to the last round.
