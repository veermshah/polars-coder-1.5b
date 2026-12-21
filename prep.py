"""Reproduce the pandas source data for the NL->Polars pipeline.

Downloads Rahima411/text-to-pandas and writes:
  pandas_train.json : train rows whose gold pandas executes & is non-empty on
                      synthetic data (the clean subset worth translating).
  pandas_test.json  : the raw test split (gen_data.py filters it at build time).

Then run:  python gen_data.py   (translate + execution-verify -> Polars labels)
"""
import json, os
from datasets import load_dataset
import harness as H

HERE = os.path.dirname(os.path.abspath(__file__))


def executable(inp, q):
    q = (q or "").strip()
    if not q or not q.startswith(("result", "count")):
        return False
    tables = H.parse_schema(inp)
    if not tables:
        return False
    try:
        env = H.build_env(tables, q)
        val = H.exec_pandas(env, q)
        _ = H.canon(val)
        return True
    except Exception:
        return False


def main():
    ds = load_dataset("Rahima411/text-to-pandas")
    print("splits:", {k: len(v) for k, v in ds.items()})

    train = [{"input": r["Input"], "query": r["Pandas Query"]}
             for r in ds["train"] if executable(r["Input"], r["Pandas Query"])]
    json.dump(train, open(os.path.join(HERE, "pandas_train.json"), "w", encoding="utf-8"))
    print(f"pandas_train.json: {len(train)} executable rows "
          f"({100*len(train)/len(ds['train']):.1f}% of {len(ds['train'])})")

    test = [{"input": r["Input"], "query": r["Pandas Query"]} for r in ds["test"]]
    json.dump(test, open(os.path.join(HERE, "pandas_test.json"), "w", encoding="utf-8"))
    print(f"pandas_test.json: {len(test)} raw rows")
    print("PREP_DONE -> now run: python gen_data.py")


if __name__ == "__main__":
    main()
