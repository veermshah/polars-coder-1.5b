"""Execution-accuracy eval for NL->Polars.

The model emits Polars; we execute it on synthetic data and compare its result,
row by row (in order, if the question asks for a sort), to the answer produced by the item's GOLD PANDAS query on the same
data. The pandas gold is the ground truth, so the translator plays no part in
scoring — only in producing training labels.

Scored set = items whose gold pandas runs AND returns a non-empty result.

Modes:
  --sanity  score the stored (verified) Polars translation as the prediction
            (harness self-test; should be ~100%).
  --base    evaluate the base model with no adapter.
  (default) evaluate the fine-tuned adapter.
  --save F  write the raw predictions to F.
  --preds F score predictions saved earlier. Needs no GPU, so scoring changes don't mean regenerating.
"""
import os, re, json, argparse, random
import harness as H

TESTJSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_polars.json")
ADAPTER_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "adapter")
SYSTEM = ("You are a Polars expert. Given one or more table schemas and a question, "
          "write a single line of Polars code that assigns the answer to a variable "
          "named `result`. Output only the code, no explanation.")
SEED = 7
MARK = "Table Name:"
COL_RE = re.compile(r"([A-Za-z_]\w*)\s*\(([^()]*)\)")


def schema_txt(inp):
    tables, idx, last = [], 0, 0
    for n, cols, e in H._scan(inp):
        if cols:
            tables.append(f"{n}({', '.join(c for c, _ in cols)})")
    return "\n".join(tables)


def clean_code(text):
    t = text.strip()
    if "```" in t:
        m = re.search(r"```(?:python)?\s*(.*?)```", t, re.S)
        if m:
            t = m.group(1).strip()
    lines = [ln for ln in t.splitlines() if ln.strip()]
    return "\n".join(lines).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--adapter", default=ADAPTER_DEFAULT)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--save")
    ap.add_argument("--preds")
    args = ap.parse_args()

    data = json.load(open(TESTJSON, encoding="utf-8"))
    random.Random(SEED).shuffle(data)
    data = data[: args.n]
    print(f"loaded {len(data)} benchmark questions")

    if args.preds:
        preds = json.load(open(args.preds, encoding="utf-8"))
        if len(preds) != len(data):
            raise SystemExit(f"{args.preds} holds {len(preds)} predictions for {len(data)} questions")
    elif args.sanity:
        preds = [ex["polars"] for ex in data]
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
        tok = AutoTokenizer.from_pretrained(BASE)
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0})
        if not args.base:
            model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        preds = []
        for i, ex in enumerate(data):
            user = f"Schema:\n{schema_txt(ex['input'])}\n\nQuestion: {H.question_of(ex['input'])}"
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=128, do_sample=False,
                                   pad_token_id=tok.eos_token_id)
            preds.append(clean_code(tok.decode(g[0][in_len:], skip_special_tokens=True)))
            if (i + 1) % 50 == 0:
                print(f"  generated {i+1}/{len(data)}")

    if args.save:
        json.dump(preds, open(args.save, "w", encoding="utf-8"), indent=0)

    score = {"sorted": [0, 0], "other": [0, 0]}   # [matched, scored]
    fails = []
    for ex, pred in zip(data, preds):
        tables = H.parse_schema(ex["input"])
        if not tables:
            continue
        try:
            env, ordered = H.drop_sort_ties(H.build_env(tables, ex["pandas"]), ex["pandas"])
            gold_val = H.exec_pandas(env, ex["pandas"])
            if not H.nonempty(gold_val):
                continue
        except Exception:
            continue
        bucket = score["sorted" if ordered else "other"]
        bucket[1] += 1
        try:
            if H.same_answer(gold_val, H.exec_polars(H.to_polars_env(env), pred), ordered):
                bucket[0] += 1
            else:
                fails.append(H.question_of(ex["input"])[:70])
        except Exception as err:
            fails.append(f"[{type(err).__name__}] " + H.question_of(ex["input"])[:62])

    match, gold_ok = (sum(v[i] for v in score.values()) for i in (0, 1))
    tag = "SANITY verified-polars-as-pred" if args.sanity else (args.preds or ("BASE" if args.base else "FINE-TUNED"))
    print(f"\n=== {tag} ===")
    print(f"scored set (gold runs & non-empty): {gold_ok}/{len(data)}")
    print(f"execution accuracy: {match}/{gold_ok} = {100*match/max(gold_ok,1):.1f}%")
    for name, (m, n) in score.items():
        print(f"  {name:6s} questions: {m}/{n} = {100*m/max(n,1):.1f}%")
    if not args.sanity:
        print("sample misses:")
        for f in fails[:12]:
            print("  ", f)


if __name__ == "__main__":
    main()
