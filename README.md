# polars-coder-1.5b

Natural-language → **[Polars](https://pola.rs)** code. A QLoRA fine-tune of
`Qwen/Qwen2.5-Coder-1.5B-Instruct` that turns a question about one or more tables
into a single line of Polars.

**Model:** https://huggingface.co/veermshah/polars-coder-1.5b
&nbsp;·&nbsp; **Results are being rerun**, see [Results](#results)

Third piece in a portfolio on *natural-language interfaces to data*:
[duckdb-coder-1.5b](https://github.com/veermshah/duckdb-coder-1.5b) (NL→SQL) ·
[pandas-coder-1.5b](https://github.com/veermshah/pandas-coder-1.5b) (NL→pandas) ·
**polars-coder-1.5b** (NL→Polars).

## The idea: self-verifying training data

Rather than trust hand-written or LLM-generated NL→Polars labels, this repo *manufactures* the labels and then *proves each one
correct* by execution:

```
text-to-pandas (executable subset)
    │  translate.py      rule-based pandas → Polars
    ▼
candidate Polars
    │  gen_data.py       run pandas gold AND Polars on the same synthetic table
    ▼
keep row  ⇔  same_answer(pandas_result, polars_result)
```

Every kept label is an execution-verified Polars program. From 20,970 clean
pandas rows the released model's build kept **19,974** verified NL→Polars pairs (95.3%).

At scoring time the model's Polars is executed and compared with the answer of the
item's *pandas* gold query, so a correct answer reached by any Polars code counts.
The translator does decide which questions are in the test set: only ones it can
translate are kept.

## Reproduce

```bash
pip install -r requirements.txt
# torch must come from the cu128 index on Blackwell GPUs — see requirements.txt

python prep.py        # download text-to-pandas, keep executable pandas gold
python gen_data.py    # translate + execution-verify  -> train_polars.json / test_polars.json
python train.py       # QLoRA fine-tune  -> out/adapter

python eval_bench.py --sanity   # harness self-test (expect 500/500)
python eval_bench.py --base --save base.json    # base model
python eval_bench.py --save tuned.json          # fine-tuned
python eval_bench.py --preds tuned.json         # rescore saved answers, no GPU needed

python -m pytest test_harness.py                # scoring tests (pip install pytest)
```

## Files

| File | Purpose |
|------|---------|
| `harness.py` | schema parsing, synthetic-data synthesis, sandboxed pandas+Polars execution, answer comparison |
| `translate.py` | rule-based pandas → Polars translator (proposes labels; execution decides) |
| `gen_data.py` | translate + execution-verify → the Polars training/eval sets |
| `prep.py` | download the source corpus and keep the executable pandas subset |
| `train.py` | QLoRA fine-tune on the verified pairs |
| `eval_bench.py` | execution-accuracy benchmark (model Polars vs pandas gold answer) |

## Results

The first release reported these scores (n=500):

| Model | Execution accuracy, original scoring |
|-------|---------------------------:|
| Qwen2.5-Coder-1.5B-Instruct (base) | 0.6% (3/500) |
| polars-coder-1.5b | 88.2% (441/500) |

**Don't compare the two.** The original scoring had three bugs, fixed since:

- Any answer containing `import` was marked wrong, including a correct one that began
  with `import polars as pl`. This can only have lowered a score, and most likely
  lowered the base model's.
- Row order was ignored, so a sort in the wrong direction passed. Values also didn't
  have to line up row by row. This can only have raised a score.
- The safety check matched raw text, so code like `photos.filter(...)` was refused
  because it contains `os.`.

Both models need a rerun with the fixed scoring. New numbers will replace the table.

Scope: filter, select, sort, scalar/multi aggregation, row counts, distinct values,
single-key group-by counts. See the [model card](https://huggingface.co/veermshah/polars-coder-1.5b)
for limitations (notably: string literals are lower-cased).

## License

Code MIT (`LICENSE`). Model weights CC-BY-SA-4.0 (inherited from the text-to-pandas
corpus). Base model Apache-2.0.
