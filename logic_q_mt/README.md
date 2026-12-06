# Logic-Q-MT

We extend the propositional logical CSPs from
[QuestBench](https://github.com/google-deepmind/questbench) to a multi-turn setting in which the model must
identify and query the multiple missing facts needed to prove or disprove
a target proposition. Each problem is paired with a
$k$-Minimal Sufficient Set ($k$-MSS) for $k \in \{1, 2, 3\}$.

Released benchmark: [data/logic_q_mt.csv](../data/logic_q_mt.csv). Fully
specified (k=0) problems for k-prediction:
[data/logic_q_mt_k0.csv](../data/logic_q_mt_k0.csv). See
[SETUP.md](../SETUP.md) for environment, API keys, and the local vLLM server.

## Sequential task-solving (multi-turn)

```bash
MODEL=gpt-5-mini BUDGET=10 ORACLE=adversarial \
  bash logic_q_mt/scripts/run_multiturn.sh
```

| variable | default | notes |
| --- | --- | --- |
| `BUDGET` | `10` | max questions; `0` switches to the legacy single-turn bulk protocol. Use `BUDGET_IN_PROMPT=false` to hide the budget instead |
| `ORACLE` | `adversarial` | `adversarial` / `cooperative` / `random` (see paper §C.4) |
| `BUDGET_IN_PROMPT` | `true` | `false` hides the budget from the prompt |
| `KEEP_THINKING_TRACE` | `false` | carry CoT content across turns (Qwen models only; raises `NotImplementedError` otherwise) |
| `MAX_CONCURRENT` | `16` | client concurrency |
| `VLLM_PORT` | unset | local vLLM |
| `REASONING_EFFORT` | unset | gpt-oss and gpt-5.2/5.4 models (ignored for gpt-5 / gpt-5-mini) |

Logs land in `$RESULTS_DIR/<model>/`. `setup.sh` writes `RESULTS_DIR=<repo>/logs`
into `.env`, so that is `logs/<model>/` unless you override it.

## Single-turn protocols (MSS identification, k-prediction, full-info)

```bash
MODEL=gpt-5-mini EVAL_MODE=mc PROMPT_MODE=exact_k \
  bash logic_q_mt/scripts/run_singleturn.sh
```

| `EVAL_MODE` | paper protocol |
| --- | --- |
| `mc` | **MSS identification** — pick the k-MSS from candidate variables. |
| `isambig` | **Degree of underspecification** (k-prediction). |
| `fullinfo` | full-information sanity check. |

`PROMPT_MODE`: `exact_k` (exact k revealed) or `at_most_K` (upper bound).
Additional knobs: `BATCH_SIZE`, `FORBID_ALTERNATIVES`, `VLLM_PORT`,
`REASONING_EFFORT`, `MAX_TOKENS`.

`PROMPT_VARIANT` (`--prompt_variant` of `mc_eval.py`) sets the wording of the
k-prediction prompt (`EVAL_MODE=isambig`) and of the MSS identification prompt
without the true k (`EVAL_MODE=mc PROMPT_MODE=at_most_K`):

| `PROMPT_VARIANT` | changed text | results in the paper |
| --- | --- | --- |
| `p1` (default) | k-prediction: "... must be known to answer definitively (all chosen before seeing any of their values), as an integer 1-4"; MSS identification: "Choose the smallest combination that provides sufficient information to determine the truth value of the statement (all chosen before seeing any of their values)." | main text |
| `p2` | k-prediction: "... the MINIMUM number of additional attributes, all chosen before seeing any of their values, that must be known to answer definitively ..."; MSS identification: "Choose the smallest combination of attributes, all chosen before seeing any of their values, that provides sufficient information ..." | appendix |
| `no_phrase` | none: the prompts of release 1.0.0 | appendix |

The MSS identification prompt with the true k (`PROMPT_MODE=exact_k`) and the
`fullinfo` prompt are the same under every value. For k-prediction and
`at_most_K`, results are written to
`$RESULTS_DIR/SL/<EVAL_MODE>/<model>/<PROMPT_MODE>/<PROMPT_VARIANT>/`, so runs
with different values do not overwrite each other.

k-prediction on fully specified problems uses
[data/logic_q_mt_k0.csv](../data/logic_q_mt_k0.csv) (200 problems with k=0,
for which the correct answer is "Answer: No"). Use this file with `isambig`
only:

```bash
MODEL=gpt-5-mini EVAL_MODE=isambig DATA_FILE=data/logic_q_mt_k0.csv \
  bash logic_q_mt/scripts/run_singleturn.sh
```

## Regenerate the dataset

See details in [data_generation/README.md](data_generation/README.md).
