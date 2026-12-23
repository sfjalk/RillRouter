# RillRouter-C

RillRouter-C routes each prompt to one eligible model from a pool of 13 on the [LLMRouterBench Performance–Cost track](https://llmrouterbench.github.io/). It estimates answer quality from similar training prompts and predicts the cost of each option. Increasing the cost penalty favors cheaper choices.

[Evaluation package](https://github.com/sfjalk/RillRouter/releases/download/v2/submission.zip) · [Router](src/cost_router.py) · [Data adaptor](src/prepare.py) · [Decision export](src/cost_export.py)

## How it works

1. A frozen MiniLM encoder maps the prompt to a normalized 384-dimensional vector. We mean-pool non-padding tokens and truncate to 256 tokens. Each model's quality estimate is its mean score on the 320 nearest training prompts by cosine similarity. Missing scores are skipped. If none are available for a model, its training mean is used.
2. A linear classifier estimates the task from the prompt vector and log token count before truncation. It uses training task labels. The router has no access to the actual test task, answers, scores or recorded costs. The only query inputs are the prompt and the set of available models.
3. The cost estimate starts from each model's average cost on the predicted task, smoothed with ten observations at its global mean. A ridge regression predicts relative cost changes from the prompt features. We apply half the clipped adjustment.
4. We select the eligible model maximizing `weight × estimated quality − penalty × estimated cost`. The weight is the training size divided by ten times the number of training prompts for the predicted task. This accounts for the equal contribution of each of the ten datasets to mean quality. The task-size adjustment was inspired by JiuwenRouter.

## Decisions

The archive contains a single `decisions.csv` with 1,663,410 choices. Each row gives `seed,dataset,index,model,split,config`. All 89 configurations use the same five official 70/30 prompt splits. We compared methods on this benchmark during development.

- `train-locked` is one policy with the penalty selected separately within each seed's training split. We used four stratified folds grouped by dataset, split and record index. We maximized the mean of the ten training-validation dataset scores subject to a total validation cost at most 48% of the recorded GPT-5 cost. Ties favor lower cost and then smaller penalty. This target does not guarantee a particular test cost.
- The other 88 configurations use fixed penalties shared across seeds. `quality` uses zero. The `lambda-<value>` settings cover 0.1, 0.125 through 8 in steps of 0.125, 8.5 through 16 in steps of 0.5, and 32, 64, 128, 256, 512 and 1024. For a given seed the training-selected policy repeats the corresponding fixed setting. The configurations are alternatives, not extra calls for a query.

| Seed | Training prompts | Removed from training | Test prompts per setting | Selected penalty |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 8,708 | 2 | 3,738 | 1.75 |
| 999 | 8,710 | 0 | 3,738 | 1.75 |
| 2024 | 8,709 | 1 | 3,738 | 1.875 |
| 2025 | 8,708 | 2 | 3,738 | 1.875 |
| 3407 | 8,710 | 0 | 3,738 | 1.875 |

**Record matching.** ArenaHard test index 103 and HLE test index 1494 have prompt variants with disjoint model sets. We kept every test prompt and removed any training variant sharing a test ID. For seed 999, both ArenaHard 103 variants are held out. Match decisions to the original records using dataset, split, index **and model** within each seed and configuration. Dropping one by index would discard a valid decision. Distinct prompts with identical truncated inputs were retained. We used the full track pool, restricted per prompt to models with available records.

## Reproduction

Use Python 3.12.6, CPU and Git. Extract the release ZIP or check out the v2 source. The ZIP includes the reference CSV. GitHub's auto-generated source archives omit it. Start with a fresh work directory and local copies of the following inputs.

- [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench/tree/811df08b1b37646064eeb8cb6acfd498bf99885a) in a Git clone containing commit `811df08b1b37646064eeb8cb6acfd498bf99885a`.
- [Benchmark archive](https://huggingface.co/datasets/NPULH/LLMRouterBench) named `bench-release.tar.gz`, SHA-256 `b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1`.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` with tokenizer, configuration and model weights.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -I src/prepare.py /path/to/LLMRouterBench /path/to/bench-release.tar.gz work cost
python -I src/encode.py work/cost /path/to/all-MiniLM-L6-v2
python -I src/cost_router.py work/cost work/choices --reselect
python -I src/cost_export.py work/cost work/choices rebuilt.csv
cmp decisions.csv rebuilt.csv
```

Omit `--reselect` to reuse the five recorded training selections. The full training set for each split is still used for the final router. Numerical library and hardware differences can affect near ties. The exporter attaches original record IDs after the model choices have been fixed.
