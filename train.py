"""QLoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct for NL -> Polars code.

Single 16GB GPU (RTX 5070 Ti, sm_120): 4-bit NF4 base + LoRA adapters. Trains
on train_polars.json, whose every label is an execution-verified Polars
translation of a text-to-pandas gold query (see gen_data.py).
"""
import os, re, json, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SMOKE = bool(os.environ.get("SMOKE"))
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "out" + ("_smoke" if SMOKE else ""))
MAXLEN = 1024

SYSTEM = (
    "You are a Polars expert. Given one or more table schemas and a question, "
    "write a single line of Polars code that assigns the answer to a variable "
    "named `result`. Output only the code, no explanation."
)

MARK = "Table Name:"
COL_RE = re.compile(r"([A-Za-z_]\w*)\s*\(([^()]*)\)")


def schema_and_question(inp):
    """Reformat the raw Input into a clean 'Schema:/Question:' user prompt."""
    tables, idx, last = [], 0, 0
    while True:
        k = inp.find(MARK, idx)
        if k < 0:
            break
        rest = inp[k + len(MARK):]
        m = re.match(r"\s*([A-Za-z_]\w*)\s*", rest)
        if not m:
            idx = k + len(MARK); continue
        p = rest.find("(", m.end())
        if p < 0:
            idx = k + len(MARK); continue
        depth, end = 0, -1
        for i in range(p, len(rest)):
            if rest[i] == "(": depth += 1
            elif rest[i] == ")":
                depth -= 1
                if depth == 0: end = i; break
        if end < 0:
            idx = k + len(MARK); continue
        cols = [c.lower() for c, _ in COL_RE.findall(rest[p + 1:end])]
        if cols:
            tables.append(f"{m.group(1)}({', '.join(cols)})")
        last = k + len(MARK) + end + 1
        idx = last
    question = inp[last:].strip()
    return f"Schema:\n{chr(10).join(tables)}\n\nQuestion: {question}"


tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def to_prompt_completion(ex):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": schema_and_question(ex["input"])}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return {"prompt": prompt, "completion": ex["polars"].strip()}


rows = json.load(open(os.path.join(HERE, "train_polars.json"), encoding="utf-8"))
ds = Dataset.from_list(rows)
ds = ds.map(to_prompt_completion, remove_columns=ds.column_names)
ds = ds.filter(lambda e: len(e["completion"]) > 0)
split = ds.train_test_split(test_size=300, seed=42)
train_ds, val_ds = split["train"], split["test"]
if SMOKE:
    train_ds, val_ds = train_ds.select(range(200)), val_ds.select(range(50))
print(f"train={len(train_ds)} val={len(val_ds)} SMOKE={SMOKE}")

bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, torch_dtype=torch.bfloat16, device_map={"": 0},
)
model.config.use_cache = False

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)

cfg = SFTConfig(
    output_dir=OUTDIR,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=2,
    max_steps=5 if SMOKE else -1,
    lr_scheduler_type="cosine",
    warmup_steps=5 if SMOKE else 40,
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    optim="paged_adamw_8bit",
    logging_steps=1 if SMOKE else 25,
    save_strategy="no" if SMOKE else "epoch",
    eval_strategy="no" if SMOKE else "epoch",
    max_length=MAXLEN,
    completion_only_loss=True,
    packing=False,
    report_to="none",
    dataloader_num_workers=0,
)

trainer = SFTTrainer(
    model=model, args=cfg, train_dataset=train_ds, eval_dataset=val_ds,
    processing_class=tok, peft_config=lora,
)
trainer.train()
trainer.save_model(os.path.join(OUTDIR, "adapter"))
tok.save_pretrained(os.path.join(OUTDIR, "adapter"))
print("TRAIN_DONE ->", os.path.join(OUTDIR, "adapter"))
