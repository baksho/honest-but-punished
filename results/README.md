# Results

| File | Contents | Made by |
|---|---|---|
| `main_results.csv` | both tests for every run, at the main grading rule (overlap at least 0.6) | `scripts/reproduce_results.py` |
| `grading_sensitivity.csv` | the same at overlaps 0.5, 0.6, 0.7, 0.8 and 1.0 | `scripts/reproduce_results.py` |
| `learned_contract_check.csv` | simulated contracts whose threshold is learned from past contracts | `scripts/check_learned_contract.py` |
| `mmlu_sigma_by_model.csv` | shared error of nine models on MMLU | earlier analysis; only the Qwen2.5-0.5B rows can be rebuilt here (`scripts/estimate_mmlu.py`), the rest came from public leaderboard logs that are not copied |

Costs are shares of what an agent could gain by raising its claimed confidence from 0 to 1. `sigma` is the shared error, `floor_cost` the cost that would remain with unlimited questions (bell-shaped errors).
