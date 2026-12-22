# polars-coder-1.5b

[![polars-coder-1.5b demo](media/demo.gif)](media/demo.mp4)

[Watch the 21-second demo](media/demo.mp4)

Natural-language → **[Polars](https://pola.rs)** code. A QLoRA fine-tune of
`Qwen/Qwen2.5-Coder-1.5B-Instruct` that turns a question about one or more tables
into a single line of Polars.

**Model:** https://huggingface.co/veermshah/polars-coder-1.5b
&nbsp;·&nbsp; **Execution accuracy: 0.6% (base) → 88.2% (fine-tuned)**

Third piece in a portfolio on *natural-language interfaces to data*:
[duckdb-coder-1.5b](https://github.com/veermshah/duckdb-coder-1.5b) (NL→SQL) ·
[pandas-coder-1.5b](https://github.com/veermshah/pandas-coder-1.5b) (NL→pandas) ·
**polars-coder-1.5b** (NL→Polars).

## The idea: self-verifying training data

There is no public NL→Polars dataset. Rather than trust a hand-written or
LLM-generated one, this repo *manufactures* the labels and then *proves each one
correct* by execution:

```
text-to-pandas (executable subset)
    │  translate.py      rule-based pandas → Polars
    ▼
candidate Polars
    │  gen_data.py       run pandas gold AND Polars on the same synthetic table
    ▼
keep row  ⇔  canon(polars_result) == canon(pandas_result)
```

Every kept label is an execution-verified Polars program. From 20,970 clean
pandas rows this yields **19,974** verified NL→Polars pairs (95.3%); only 18 rows
across the whole corpus were ambiguous enough to drop.

The **evaluation is independent of the translator**: the model's Polars is executed
and compared by value to the answer of the item's *pandas* gold query — so a correct
answer reached by any Polars code counts, and the data-gen translator never appears
at scoring time.

## Reproduce

```bash
pip install -r requirements.txt
# torch must come from the cu128 index on Blackwell GPUs — see requirements.txt

python prep.py        # download text-to-pandas, keep executable pandas gold
python gen_data.py    # translate + execution-verify  -> train_polars.json / test_polars.json
python train.py       # QLoRA fine-tune  -> out/adapter

python eval_bench.py --sanity   # harness self-test (expect 500/500)
python eval_bench.py --base     # base model  (expect ~0.6%)
python eval_bench.py            # fine-tuned  (expect ~88%)
```

## Files

| File | Purpose |
|------|---------|
| `harness.py` | schema parsing, synthetic-data synthesis, sandboxed pandas+Polars execution, value canonicalizer |
| `translate.py` | rule-based pandas → Polars translator (proposes labels; execution decides) |
| `gen_data.py` | translate + execution-verify → the Polars training/eval sets |
| `prep.py` | download the source corpus and keep the executable pandas subset |
| `train.py` | QLoRA fine-tune on the verified pairs |
| `eval_bench.py` | execution-accuracy benchmark (model Polars vs pandas gold answer) |

## Results

| Model | Execution accuracy (n=500) |
|-------|---------------------------:|
| Qwen2.5-Coder-1.5B-Instruct (base) | 0.6% (3/500) |
| **polars-coder-1.5b** | **88.2% (441/500)** |

Scope: filter, select, sort, scalar/multi aggregation, row counts, distinct values,
single-key group-by counts. See the [model card](https://huggingface.co/veermshah/polars-coder-1.5b)
for limitations (notably: string literals are lower-cased).

## License

Code MIT (`LICENSE`). Model weights CC-BY-SA-4.0 (inherited from the text-to-pandas
corpus). Base model Apache-2.0.
