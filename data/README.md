# MT-InfoSeek Data

This directory contains the released, non-clinical benchmark data used by
MT-InfoSeek. The tasks evaluate whether a model can recognize missing
information, ask targeted follow-up questions, and answer only after it has
enough evidence.

The runnable smoke subsets live in [smoke/](smoke/) and are used by
`python run_eval.py --datasets all --model <model>` by default. Pass `--full`
to evaluate the released full non-clinical dataset. ClinGuide-MT data curation scripts are included, but the curated clinical algorithms are not released in this repository.

## Files

| file | task | format | notes |
| --- | --- | --- | --- |
| [logic_q_mt.csv](logic_q_mt.csv) | Logic-Q-MT | CSV | Propositional-logic instances with hidden facts, rules, admissible queries, and minimal sufficient query sets. |
| [logic_q_mt_k0.csv](logic_q_mt_k0.csv) | Logic-Q-MT, k=0 | CSV | 200 fully specified problems for the k-prediction protocol, built from `logic_q_mt.csv`. |
| [gsme_q_mt.csv](gsme_q_mt.csv) | GSME-Q-MT | CSV | Grade-school math word problems converted to symbolic CSPs with multiple held-out quantities. |
| [gsme_q_mt_ext.csv](gsme_q_mt_ext.csv) | GSME-Q-MT-Ext | CSV | Structurally richer symbolic arithmetic graphs with distractor variables and additional graph metadata. |
| [genereg_mt.jsonl](genereg_mt.jsonl) | GeneReg-MT | JSONL | Boolean gene-regulatory-network tasks with observed gene values, feasible target outcomes, and minimal sufficient gene-query sets. |
| [data_20q.py](data_20q.py) | 20 Questions | Python source | Candidate pools for Common, THING200, BIG-bench concepts, and category-specific pools. |
| [smoke/](smoke/) | smoke subsets | mixed | Small subsets for setup validation and fast end-to-end checks. |

The full evaluation uses Logic-Q-MT, GSME-Q-MT, GSME-Q-MT-Ext, the GeneReg-MT
task families in `run_eval.py`, and both 20Q Common and THING200. The
smoke evaluation uses small representative subsets and only the first six 20Q
Common targets.

## Task Descriptions

### Logic-Q-MT

Logic-Q-MT extends QuestBench Logic-Q to a multi-turn setting. Each row is a
Horn-SAT style problem where some propositional facts are hidden. The model sees
known true/false facts, a target proposition, and rules. It must ask for enough
hidden facts to determine the target truth value.

Fields:

- `k`: number of hidden facts in the canonical minimal sufficient set.
- `known_facts`, `known_untrue_facts`: facts initially revealed to the model.
- `rules`: conjunctive implication rules.
- `goal`: target proposition.
- `gt_qs`: canonical sufficient queries.
- `all_valid_qs_forbid_alternatives`: admissible queries under the stricter
  forbid-alternatives evaluation mode.

#### Fully specified problems (k=0)

[logic_q_mt_k0.csv](logic_q_mt_k0.csv) holds 200 fully specified problems for
the k-prediction protocol (`EVAL_MODE=isambig` in
[../logic_q_mt/README.md](../logic_q_mt/README.md)), where the correct answer
is "Answer: No". Each row is built from one row of `logic_q_mt.csv`: the values
of that problem's minimal sufficient set (`gt_qs`) are added to its known
facts, using one of the two value assignments stored in
`gt_q_to_derivations_min_rules`. Rules and goal are unchanged. A Horn-SAT check
confirms that the goal is undetermined in the source problem and determined in
the k=0 problem. The 200 rows have 200 distinct (rules, goal) pairs; 67, 67 and
66 of them come from problems with k = 1, 2 and 3, and each assignment type
covers 100 rows.

Fields not in `logic_q_mt.csv`:

- `source_sample_id`: `sample_id` of the source row in `logic_q_mt.csv`
  (equal to `sample_id`).
- `source_k`: `k` of the source problem.
- `k0_assignment`: `all_true` (every variable of the minimal sufficient set is
  true, and the goal is true) or `one_false` (one of them is false, and the
  goal is false).
- `k0_target_value`: truth value of the goal in the k=0 problem.
- `n_known_facts_source`: number of known true and untrue facts in the source
  problem.

`k` is 0, and `known_facts` and `known_untrue_facts` include the added values.
The other columns are copied from the source row and describe the source
problem (for example, `gt_qs` lists the variables whose values were added);
they are kept so that the single-turn evaluator can read the file. The
`logic_q_mt.csv` columns `cannot_ask_facts_sets`,
`all_valid_qs_forbid_alternatives`, `inferred_variable_values` and the three
`num_*` counts are omitted, so the file is not an input for the multi-turn
protocol.

### GSME-Q-MT and GSME-Q-MT-Ext

GSME-Q-MT converts GSM-style math word problems into symbolic constraint
systems and masks multiple quantities. The model must ask for missing variable
values before solving for the final answer.

GSME-Q-MT-Ext keeps the same high-level task but uses richer generated
dependency graphs, larger variable sets, distractors, and graph-structure
metadata.

Common fields include:

- `Full Problem`: original word problem.
- `Rewritten Problem`: under-specified version shown to the model.
- `CSP`, `Variables`, `Equations`: symbolic representation.
- `Possible Questions`: admissible follow-up questions.
- `Given_Conditions`: information already available.
- `k`: number of missing variables.
- `goal_var`: variable needed for the final answer.

### GeneReg-MT

GeneReg-MT builds information-seeking tasks from published Boolean
gene-regulatory-network models. A row describes an observed partial
gene-expression assignment and the target outcome to determine. The evaluator
asks the model to query additional gene values until the target is uniquely
identified.

Fields:

- `model`, `n_nodes`, `var_names`: source Boolean network metadata.
- `target_type`: type of target being determined.
- `observed`: gene values initially revealed to the model.
- `minimal_sufficient_sets`: gene sets sufficient to determine the target.
- `feasible_target_values`: target outcomes still compatible with the observed
  values.
- `branches`: representative target-specific states used by the evaluator.

GeneReg assets needed to regenerate or evaluate the tasks are handled by
[../setup.sh](../setup.sh) and documented in [../SETUP.md](../SETUP.md).

### 20 Questions

20 Questions uses finite candidate pools instead of row-wise CSV/JSON records.
The guesser asks yes/no questions about a hidden target sampled from a pool. The
offline evaluator can score question quality by estimating how much each
question reduces uncertainty over the candidate set.

The public pools are defined in [data_20q.py](data_20q.py):

- `COMMON`: combined common Animals, Places, Food, and Objects concepts.
- `THING200`: object/entity pool used for the full 20Q evaluation.

## Regeneration

Each task's regeneration pipeline lives with the corresponding task code:

- [../logic_q_mt/data_generation/README.md](../logic_q_mt/data_generation/README.md)
- [../gsme_q_mt/data_generation/base/README.md](../gsme_q_mt/data_generation/base/README.md)
- [../gsme_q_mt/data_generation/ext/README.md](../gsme_q_mt/data_generation/ext/README.md)
- [../genereg_mt/data_generation/README.md](../genereg_mt/data_generation/README.md)

The released benchmark files in this directory are the files consumed by
`run_eval.py`, except `logic_q_mt_k0.csv`, which
`logic_q_mt/scripts/run_singleturn.sh` reads; regeneration is optional.
