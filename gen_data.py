"""Build execution-verified NL->Polars training/eval data.

For each pandas item: synthesize data, run the gold pandas (must run & be
non-empty), translate the pandas to Polars, run the Polars on the SAME data,
and keep the item only when the two answers match (H.same_answer). Every kept row thus
has a Polars label that is provably correct on the synthetic instance.

The eval/test set stores the pandas gold (the ground-truth answer source); the
model is scored by executing its Polars against that answer, so the translator
never appears at eval time.
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
from translate import to_polars

HERE = os.path.dirname(os.path.abspath(__file__))


def verify(inp, pandas_q):
    """Return a verified Polars string for this item, or None."""
    tables = H.parse_schema(inp)
    if not tables:
        return None, "no_schema"
    pol = to_polars(pandas_q)
    if pol is None:
        return None, "untranslated"
    try:
        env, ordered = H.drop_sort_ties(H.build_env(tables, pandas_q), pandas_q)
        gold = H.exec_pandas(env, pandas_q)
        if not H.nonempty(gold):
            return None, "empty_gold"
    except Exception:
        return None, "pandas_err"
    try:
        penv = H.to_polars_env(env)
        pv = H.exec_polars(penv, pol)
        if H.same_answer(gold, pv, ordered):
            return pol, "ok"
        return None, "mismatch"
    except Exception:
        return None, "polars_err"


def run(src_path, out_path, keep_pandas, limit):
    rows = json.load(open(src_path, encoding="utf-8"))
    if limit:
        rows = rows[:limit]
    kept, stats = [], {}
    for ex in rows:
        q = (ex.get("query") or "").strip()
        pol, why = verify(ex["input"], q)
        stats[why] = stats.get(why, 0) + 1
        if pol is None:
            continue
        rec = {"input": ex["input"], "polars": pol}
        if keep_pandas:
            rec["pandas"] = q
        kept.append(rec)
    json.dump(kept, open(out_path, "w", encoding="utf-8"))
    tot = len(rows)
    print(f"{os.path.basename(src_path)}: kept {len(kept)}/{tot} ({100*len(kept)/max(tot,1):.1f}%)")
    for k, v in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"   {k:14s} {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run(os.path.join(HERE, "pandas_train.json"),
        os.path.join(HERE, "train_polars.json"), keep_pandas=False, limit=args.limit)
    run(os.path.join(HERE, "pandas_test.json"),
        os.path.join(HERE, "test_polars.json"), keep_pandas=True, limit=args.limit)
