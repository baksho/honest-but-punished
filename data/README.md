# Data

`answers/` holds one line per model answer. File names are `dataset_model_precision.jsonl`.

| Field | Meaning |
|---|---|
| `title` | the contract: a Wikipedia article (SQuAD) or a story (CoQA) |
| `ctx`, `id` | passage and question; `id` is the dataset's own id for SQuAD, and `row_question` in the CoQA training file |
| `ans` | the model's answer |
| `lp` | log-probability the model gave its own answer (the "internal probability") |
| `conf`, `conftext` | the confidence the model stated when asked, as a number and as written |
| `f1` | word overlap with the official answer, 0 to 1 |
| `answerable`, `noans` | whether the passage holds the answer; whether the model said "no answer" |
| `em` | exact match (small models only) |

- `squad_first_110_articles.txt` lists the SQuAD articles used while the ideas were being formed. The main SQuAD test leaves them out.
- `mmlu/qwen2.5-0.5b_logits.csv` holds the scores of the four options for 5,700 MMLU questions.

**Passages, questions and official answers are not included.** They belong to the datasets, which have their own terms: [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2), [CoQA](https://huggingface.co/datasets/stanfordnlp/coqa) (several sources, each with its own licence) and [MMLU](https://huggingface.co/datasets/cais/mmlu). The notebook downloads them. The MIT licence covers the code in this repository, not the datasets or any short phrases from them that a model repeated in its answers.
