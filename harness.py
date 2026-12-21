"""Shared execution harness for the NL->Polars project.

Schema parsing and synthetic-data synthesis are inherited from the pandas
project's validated approach (balanced-paren schema scan; one DataFrame per
table with the gold query's literals injected so filters hit rows). We add a
Polars executor and a value-canonicalizer shared by pandas gold and Polars
predictions, so a gold pandas answer and a candidate Polars answer are compared
purely by value.
"""
import re, ast
import numpy as np
import pandas as pd
import polars as pl

N_ROWS = 12
SEED = 7

# ---------- schema parsing (balanced parens; from pandas project) ----------
COL_RE = re.compile(r"([A-Za-z_]\w*)\s*\(([^()]*)\)")
MARK = "Table Name:"


def _scan(inp):
    idx = 0
    while True:
        k = inp.find(MARK, idx)
        if k < 0:
            return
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
        cols = [(c.lower(), t.strip().lower()) for c, t in COL_RE.findall(rest[p + 1:end])]
        abs_end = k + len(MARK) + end + 1
        yield m.group(1), cols, abs_end
        idx = abs_end


def parse_schema(inp):
    return [(n, cols) for n, cols, _ in _scan(inp) if cols]


def question_of(inp):
    last = 0
    for _, _, e in _scan(inp):
        last = e
    return inp[last:].strip()


# ---------- synthetic data (literals injected from the gold query) ----------
def literals(code):
    strs = re.findall(r'"([^"]*)"', code) + re.findall(r"'([^']*)'", code)
    nums = [float(x) for x in re.findall(r"(?<![\w.])(-?\d+\.?\d*)(?![\w.])", code)]
    return [s for s in strs if s], nums


def numeric_cols(code):
    s = set()
    for m in re.finditer(r"\['([^']+)'\]\s*(?:>=|<=|>|<|==|!=)\s*(-?\d+\.?\d*)(?!['\"\w])", code):
        s.add(m.group(1).lower())
    for m in re.finditer(r"\['([^']+)'\]\s*\.\s*(?:sum|mean|max|min|median|std|astype|cumsum|prod|quantile)\b", code):
        s.add(m.group(1).lower())
    return s


def make_df(cols, strlits, numlits, numset, rng):
    data = {}
    n = N_ROWS
    for col, dtype in cols:
        is_num = ("int" in dtype or "float" in dtype or col in numset)
        is_float = "float" in dtype
        if is_num:
            base = (rng.integers(0, 100, n).astype(float) if is_float
                    else rng.integers(0, 100, n))
            vals = list(base)
            for i, v in enumerate(numlits[:n]):
                vals[i] = (float(v) if is_float else int(v))
            data[col] = vals
        else:
            base = [f"{col}_{rng.integers(0,1000)}" for _ in range(n)]
            for i, sx in enumerate(strlits[:n]):
                base[i] = sx
            data[col] = base
    return pd.DataFrame(data)


def build_env(tables, gold_code):
    strlits, numlits = literals(gold_code)
    numset = numeric_cols(gold_code)
    rng = np.random.default_rng(SEED)
    env = {}
    for name, cols in tables:
        env[name] = make_df(cols, strlits, numlits, numset, rng)
    return env


def to_polars_env(env):
    return {k: pl.from_pandas(v) for k, v in env.items()}


# ---------- sandboxed execution ----------
_SAFE_KEYS = ["len", "range", "min", "max", "sum", "sorted", "abs", "round",
              "list", "dict", "set", "tuple", "str", "int", "float", "bool",
              "True", "False", "None", "enumerate", "zip", "map", "filter"]
SAFE_BUILTINS = {k: (__builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k))
                 for k in _SAFE_KEYS
                 if (k in __builtins__ if isinstance(__builtins__, dict) else hasattr(__builtins__, k))}

UNSAFE = ("import", "__import__", "__builtins__", "__class__", "__subclass", "__globals__",
          "__base__", "__mro__", "getattr", "setattr", "delattr", "globals(", "locals(",
          "vars(", "open(", "exec(", "eval(", "compile(", "input(", "os.", "sys.",
          "subprocess", "shutil", "socket", "pathlib", "Path(", "breakpoint", "__dict__")


def _extract(code, g, loc):
    ns = {**g, **loc}
    if "result" in loc:
        return loc["result"]
    if "count" in loc:
        return loc["count"]
    tgt = None
    for line in code.splitlines():
        m = re.match(r"\s*([A-Za-z_]\w*)\s*=", line)
        if m:
            tgt = m.group(1)
    if tgt and tgt in ns and tgt not in ("pd", "np", "pl"):
        return ns[tgt]
    raise KeyError("no result variable")


def exec_pandas(env, code):
    if any(tok in code for tok in UNSAFE):
        raise ValueError("unsafe")
    ast.parse(code)
    g = {"__builtins__": SAFE_BUILTINS, "pd": pd, "np": np}
    g.update({k: v.copy() for k, v in env.items()})
    loc = {}
    exec(code, g, loc)  # noqa: S102 - locked-down namespace
    return _extract(code, g, loc)


def exec_polars(penv, code):
    if any(tok in code for tok in UNSAFE):
        raise ValueError("unsafe")
    ast.parse(code)
    g = {"__builtins__": SAFE_BUILTINS, "pl": pl}
    g.update({k: v.clone() for k, v in penv.items()})
    loc = {}
    exec(code, g, loc)  # noqa: S102 - locked-down namespace
    return _extract(code, g, loc)


# ---------- value canonicalization (shared; order- and float-robust) ----------
def _flatten(obj):
    if isinstance(obj, pd.DataFrame):
        return obj.values.flatten().tolist()
    if isinstance(obj, pd.Series):
        return obj.tolist()
    if isinstance(obj, pl.DataFrame):
        out = []
        for col in obj.columns:
            out.extend(obj[col].to_list())
        return out
    if isinstance(obj, pl.Series):
        return obj.to_list()
    if isinstance(obj, (np.ndarray, list, tuple)):
        return list(np.array(obj, dtype=object).flatten().tolist())
    if isinstance(obj, pd.api.extensions.ExtensionArray):  # e.g. pandas .unique() -> ArrowStringArray
        return list(np.asarray(obj, dtype=object).tolist())
    return [obj]


def canon(obj):
    out = []
    for v in _flatten(obj):
        if isinstance(v, (np.floating,)):
            v = float(v)
        if isinstance(v, (np.integer,)):
            v = int(v)
        if isinstance(v, float):
            if v.is_integer():
                v = int(v)
            else:
                v = round(v, 4)
        out.append(str(v).strip())
    return sorted(out)


def nonempty(obj):
    if isinstance(obj, (pd.DataFrame, pd.Series, pl.DataFrame, pl.Series)):
        return len(obj) > 0
    if isinstance(obj, (np.ndarray, list, tuple)):
        return len(obj) > 0
    return obj is not None and not (isinstance(obj, float) and np.isnan(obj))
