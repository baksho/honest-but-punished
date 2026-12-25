# Honest but Punished: the Calibration Floor

**Can we punish AI agents for overclaiming without punishing honest ones? Never completely, if they don't know how wrong they are.**

[![tests](https://github.com/baksho/honest-but-punished/actions/workflows/tests.yml/badge.svg)](https://github.com/baksho/honest-but-punished/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)

> **Status: research in progress.** The proofs have not been checked independently, two of the four planned model runs are still open, and nothing here is peer reviewed.

## The problem

An AI agent answers many questions under one contract and says how confident it is. Sounding confident pays, so it has a reason to exaggerate. The usual fix is a deposit: check some answers, and take the deposit if the agent was less accurate than it claimed.

But an honest agent can be wrong about *itself*. If one document is harder than it looks, its confidence is too high on every question about that document, and the agent cannot see this. To an auditor, that looks just like bluffing.

This project asks what honesty must cost in that situation, and how to keep the cost low.

## What we found

1. **There is a floor.** Any contract that makes honesty the best choice must punish some honest agents. More audits do not remove this. The floor depends only on the shared, unseen error (its size σ and its shape) and on the deposit.
2. **A simple rule reaches it.** Judge all the answers in a contract together, and take the deposit if accuracy falls too far below the claimed confidence. With a limited number of audits, the extra cost shrinks in proportion to 1/audits.
3. **It is cheaper than judging answer by answer.** In our tests so far, honest agents lose about half as much as under the cheapest truthful per-answer penalty, at the same deposit.
4. **The rule can be learned, at a price.** Learning it from past contracts, with a guarantee that no bluff gains more than 1 point, starts to pay off after roughly 200 honest contracts for bell-shaped errors. With heavy-tailed errors it gains little.

The full statements and proofs are in [`paper/proof.pdf`](paper/proof.pdf).

## Results so far

One contract is one Wikipedia article (SQuAD 2.0) or one story (CoQA) with about 20 to 28 questions. The model answers, and we use the probability it gives its own answer as its confidence. Costs are shares of what an agent could gain by bluffing from 0% to 100% confidence.

![Shared error and saving for each run, with 95% ranges](figures/main_results.png)

*Points are estimates and bars are 95% ranges over contracts. Open circles are exploratory runs, used while the ideas were being formed.*

| Model | Dataset | Contracts | Shared error σ | Our cost | Per-answer cost | Saving (95% range) |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | SQuAD | 320 | 0.054 (0.037 to 0.073): **survives** | 5.5% | 9.8% | 4.4 points (1.9 to 6.5): **cheaper** |
| Qwen2.5-7B | CoQA | 500 | 0.038 (0.020 to 0.052): **unclear** | 4.9% | 11.8% | 6.9 points (4.8 to 8.9): **cheaper** |
| Olmo-3-7B | SQuAD | 320 | *running* | | | |
| Olmo-3-7B | CoQA | 500 | *planned* | | | |

**The rules were fixed before these runs.** The shared error "survives" if its whole range is above 0.027, the point where it starts to raise the deposit needed to keep wrongful punishment at 1%. Our contract is "cheaper" if the whole range of the saving is above zero. An answer counts as correct when its word overlap with the official answer is at least 0.6. The SQuAD test uses only articles that played no part in forming the ideas.

### How to read this honestly

- **The saving comes mostly from judging many answers together,** not from the shared error. That idea is old: see Jackson and Sonnenschein (2007) on linking decisions. What we believe is new is the part of the cost that never goes away.
- **That part is modest here.** By our formula it is about 2.3 of the 5.5 points on SQuAD and 1.4 of the 4.9 on CoQA. Most of the rest comes from having few questions per contract.
- **Grading matters.** At other overlap cut-offs, the SQuAD saving becomes unclear at the loosest one (0.5). See [`results/grading_sensitivity.csv`](results/grading_sensitivity.csv).
- **No agent has been tested against the contract yet.** The costs are computed from real answers, but the bluffing is not yet real behaviour.
- **It matters most when punishment destroys value,** such as a ban or suspension. If the punishment is only money and agents do not mind risk, honest agents could simply be paid back.
- **Our contract is cheaper on average, not for everyone.** The least confident agents pay less under per-answer penalties.

## Progress

- [x] Lower bound for any contract, and a contract that reaches it
- [x] Version for a limited number of audits, exactly truthful
- [x] Same deposit as the per-answer penalty, under a simple condition
- [x] Learning the threshold from past contracts, with a guarantee
- [x] First measurements: nine models on MMLU, Qwen2.5 0.5B and 1.5B on SQuAD
- [x] Qwen2.5-7B on SQuAD and CoQA
- [ ] Olmo-3-7B on SQuAD and CoQA
- [ ] Show the floor directly: the cost should fall as questions are added, then level off above zero
- [ ] Let real LLM agents respond to the contracts and measure how much they bluff
- [ ] Independent check of the proofs
- [ ] Add the SQuAD and CoQA results to the paper, which so far covers theory, simulations and MMLU

## Try it

```bash
git clone https://github.com/baksho/honest-but-punished.git
cd honest-but-punished
pip install -e ".[dev,figures]"

pytest                                      # tests
python scripts/reproduce_results.py         # rebuild the results from the saved answers (under a minute)
python scripts/make_figures.py              # redraw the figure
python scripts/check_learned_contract.py    # simulate the learned contract
python scripts/check_theory.py              # try to break the theorems (several minutes)
```

A small example:

```python
from calibration_floor.theory import gaussian_floor, deposit_for_slash_rate

gaussian_floor(sigma=0.054, rho=1.0)           # share of honest agents that must be punished, deposit = gain
deposit_for_slash_rate(sigma=0.054, alpha=.01) # deposit needed to keep that share at 1%
```

### Run a model yourself

Open [`notebooks/run_documents.ipynb`](notebooks/run_documents.ipynb) in Google Colab, choose a GPU (a free T4 is enough for a 7B model), set `DATASET` and `MODEL`, and run all cells. Answers are saved to Google Drive after every batch, so a run continues where it stopped. Then add the finished file:

```bash
python scripts/add_answers.py doc_Olmo-3-7B-Instruct_8bit.jsonl
python scripts/reproduce_results.py && python scripts/make_figures.py
```

## What is where

```text
calibration_floor/     the code everything else uses
  theory.py              the floor, thresholds and deposits
  estimation.py          shared error and contract costs from real answers
  certificate.py         contracts learned from past data
  mmlu.py                estimator for the MMLU measurement
scripts/               rebuild results and figures, check the theory, run small models
notebooks/             Colab notebook for the model runs; earlier/ keeps the first versions
data/                  model answers, without the datasets' passages, questions or official answers
results/               tables made by the scripts
paper/                 draft with all proofs (PDF and LaTeX)
tests/                 checks on the theory, the estimates and the published numbers
```

## Related work

- M. O. Jackson and H. F. Sonnenschein, [Overcoming incentive constraints by linking decisions](https://doi.org/10.1111/j.1468-0262.2007.00737.x), Econometrica, 2007.
- J. Zhou, Z. Zhang, X. Xu and J. Wu, [Strategic calibration in LLM multi-agent systems: audited pivot scoring for truthful elicitation](https://arxiv.org/abs/2610.33728), 2026. The closest recent work we know of.
- [The Confidence Game: strategic miscalibration in human-AI delegation](https://arxiv.org/abs/2610.09371), 2026. Tells an LLM its true chance of being right and measures how much it exaggerates; relevant to our planned agent test.

This project grew out of [Verifiable Epistemic Contracts](https://github.com/baksho/verifiable-epistemic-contracts).

## Citation

GitHub shows a "Cite this repository" button, made from [`CITATION.cff`](CITATION.cff).

## Licence and AI use

The code is under the [MIT licence](LICENSE). The datasets keep their own terms: see [`data/README.md`](data/README.md).

Much of the code, the proofs and the text was developed with the help of an AI assistant (Claude).
