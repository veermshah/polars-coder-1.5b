"""Shared execution harness for the NL->Polars project.

Schema parsing and synthetic-data synthesis are inherited from the pandas
project's validated approach (balanced-paren schema scan; one DataFrame per
table with the gold query's literals injected so filters hit rows). We add a
Polars executor and an answer comparison shared by pandas gold and Polars
predictions, so a gold pandas answer and a candidate Polars answer are compared
by value, row by row, and in order when the question asks for a sort.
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


SORT_RE = re.compile(r"\.sort_values\(\s*(?:by\s*=\s*)?(\[[^\]]*\]|'[^']*'|\"[^\"]*\")")


def sort_columns(code):
    """Columns the gold pandas sorts by, or [] when it doesn't sort."""
    m = SORT_RE.search(code)
    return re.findall(r"['\"]([^'\"]+)['\"]", m.group(1)) if m else []


def drop_sort_ties(env, gold_code):
    """Make a sorted question have one right order.

    Rows that tie on the sort columns may come back in either order, so keep one of each. Returns
    (env, ordered). `ordered` is False when the gold doesn't sort, or sorts by a column it computes
    (such as a group count), where ties can't be removed up front.
    """
    cols = sort_columns(gold_code)
    hit = [k for k, df in env.items() if cols and set(cols) <= set(df.columns)]
    if not hit:
        return env, False
    return {k: (df.drop_duplicates(subset=cols).reset_index(drop=True) if k in hit else df)
            for k, df in env.items()}, True


def to_polars_env(env):
    return {k: pl.from_pandas(v) for k, v in env.items()}


# ---------- sandboxed execution ----------
_SAFE_KEYS = ["len", "range", "min", "max", "sum", "sorted", "abs", "round",
              "list", "dict", "set", "tuple", "str", "int", "float", "bool",
              "True", "False", "None", "enumerate", "zip", "map", "filter"]
SAFE_BUILTINS = {k: (__builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k))
                 for k in _SAFE_KEYS
                 if (k in __builtins__ if isinstance(__builtins__, dict) else hasattr(__builtins__, k))}

# A parsed-code guard. Matching raw text instead would also reject harmless code: `photos.filter(...)`
# contains "os.", and a column called "important" contains "import".
BLOCKED_NAMES = {"getattr", "setattr", "delattr", "globals", "locals", "vars", "open", "exec", "eval",
                 "compile", "input", "breakpoint", "os", "sys", "subprocess", "shutil", "socket", "pathlib"}
BLOCKED_ATTRS = ("read_", "scan_", "write_", "sink_", "to_csv", "to_pickle", "to_parquet", "to_json", "to_excel")
POLARS_IMPORT = re.compile(r"^[ \t]*import[ \t]+polars(?:[ \t]+as[ \t]+pl)?[ \t]*;?[ \t]*$", re.M)


def check_safe(code):
    """Raise ValueError if the code imports anything or reaches for I/O, builtins or dunders."""
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("unsafe: import")
        if isinstance(node, ast.Name) and (node.id in BLOCKED_NAMES or node.id.startswith("__")):
            raise ValueError(f"unsafe: {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr.startswith(BLOCKED_ATTRS)):
            raise ValueError(f"unsafe: .{node.attr}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value and "{" in node.value:
            raise ValueError("unsafe: format string")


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
    check_safe(code)
    g = {"__builtins__": SAFE_BUILTINS, "pd": pd, "np": np}
    g.update({k: v.copy() for k, v in env.items()})
    loc = {}
    exec(code, g, loc)  # noqa: S102 - locked-down namespace
    return _extract(code, g, loc)


def exec_polars(penv, code):
    # Polars is already in scope as `pl`, so importing it is redundant, not wrong.
    code = POLARS_IMPORT.sub("", code)
    check_safe(code)
    g = {"__builtins__": {**SAFE_BUILTINS, "print": lambda *a, **k: None}, "pl": pl, "polars": pl}
    g.update({k: v.clone() for k, v in penv.items()})
    loc = {}
    exec(code, g, loc)  # noqa: S102 - locked-down namespace
    return _extract(code, g, loc)


# ---------- comparing answers ----------
def _norm(v):
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)) or v is pd.NA or v is pd.NaT:
        return "null"
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        v = int(v) if v.is_integer() else round(v, 4)
    return str(v).strip()


def table(obj):
    """(column names or None, rows of normalized values) for any answer shape."""
    if isinstance(obj, pd.DataFrame):
        names, rows = [str(c) for c in obj.columns], obj.itertuples(index=False, name=None)
    elif isinstance(obj, pl.DataFrame):
        names, rows = obj.columns, obj.rows()
    elif isinstance(obj, (pd.Series, pl.Series, np.ndarray, list, tuple, pd.api.extensions.ExtensionArray)):
        names, rows = None, ((v,) for v in list(obj))
    else:
        names, rows = None, [(obj,)]
    return names, [tuple(_norm(v) for v in r) for r in rows]


def same_answer(gold, pred, ordered=False):
    """Do two answers hold the same table?

    Values must line up row by row. Column order never matters when both sides name the same columns.
    Row order matters only when `ordered` is set, which is when the question asks for a sort.
    """
    gn, g = table(gold)
    pn, p = table(pred)
    if gn and pn and gn != pn and len(set(gn)) == len(gn) and sorted(gn) == sorted(pn):
        idx = [pn.index(c) for c in gn]
        p = [tuple(r[i] for i in idx) for r in p]
    gw, pw = (len(g[0]) if g else 0), (len(p[0]) if p else 0)
    if gw != pw and (len(g) == 1 or gw == 1) and (len(p) == 1 or pw == 1):
        # The same list of numbers, one laid out across and the other down (df.agg(['min', 'max'])).
        g, p = [(v,) for r in g for v in r], [(v,) for r in p for v in r]
    return g == p if ordered else sorted(g) == sorted(p)


def nonempty(obj):
    if isinstance(obj, (pd.DataFrame, pd.Series, pl.DataFrame, pl.Series)):
        return len(obj) > 0
    if isinstance(obj, (np.ndarray, list, tuple)):
        return len(obj) > 0
    return obj is not None and not (isinstance(obj, float) and np.isnan(obj))
