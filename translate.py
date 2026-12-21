"""Rule-based pandas -> Polars translator.

Covers the dominant single-line pandas idioms in the text-to-pandas corpus:
filter, column projection, sort, scalar aggregation, multi-aggregation,
row count, and the two common group-by-count shapes. Returns a Polars string,
or None for anything it does not confidently handle.

Correctness is NOT assumed from this translator: gen_data.py executes both the
original pandas and the produced Polars on the same synthetic data and keeps a
row only when the results match. The translator just has to propose; execution
decides.
"""
import re

AGGS = {"mean", "sum", "max", "min", "median", "std", "count", "nunique", "first", "last"}


def _split_top(s, sep):
    """Split on `sep` only at bracket/paren depth 0."""
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur); cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def _cond_to_polars(cond, tbl):
    """Translate a pandas boolean mask into a Polars expression.

    Works by replacing every `tbl['col']` / `tbl["col"]` reference with
    pl.col('col'); pandas already parenthesizes compound &/| masks, which
    Polars requires too, so the structure carries over unchanged.
    """
    pat = re.compile(re.escape(tbl) + r"\[\s*(['\"])(.*?)\1\s*\]")
    out = pat.sub(lambda m: f"pl.col('{m.group(2)}')", cond)
    if tbl + "[" in out:          # an unresolved reference remains
        return None
    return out.strip()


def _tokenize_suffix(s):
    """Split the text after the table name into bracket / method tokens."""
    toks, i = [], 0
    while i < len(s):
        if s[i] == "[":
            depth, j = 0, i
            while j < len(s):
                if s[j] == "[": depth += 1
                elif s[j] == "]":
                    depth -= 1
                    if depth == 0: break
                j += 1
            if depth != 0: return None
            toks.append(("br", s[i + 1:j])); i = j + 1
        elif s[i] == ".":
            m = re.match(r"\.([A-Za-z_]\w*)", s[i:])
            if not m: return None
            name = m.group(1); i += m.end()
            arg = None
            if i < len(s) and s[i] == "(":
                depth, j = 0, i
                while j < len(s):
                    if s[j] == "(": depth += 1
                    elif s[j] == ")":
                        depth -= 1
                        if depth == 0: break
                    j += 1
                if depth != 0: return None
                arg = s[i + 1:j]; i = j + 1
            toks.append(("dot", name, arg))
        else:
            return None
    return toks


def _is_collist(inner):
    """A bracket inner that is a column projection like ['a','b'] or 'a'."""
    inner = inner.strip()
    if inner.startswith("[") and inner.endswith("]"):
        parts = [p.strip() for p in _split_top(inner[1:-1], ",") if p.strip()]
        cols = [re.fullmatch(r"(['\"])(.*?)\1", p) for p in parts]
        if all(cols) and cols:
            return [c.group(2) for c in cols]
    return None


def _is_singlecol(inner):
    m = re.fullmatch(r"(['\"])(.*?)\1", inner.strip())
    return m.group(2) if m else None


def _sort_args(arg):
    """Parse sort_values(by=..., ascending=...) -> (by_list, descending)."""
    by, asc = None, True
    mb = re.search(r"by\s*=\s*(\[[^\]]*\]|'[^']*'|\"[^\"]*\")", arg)
    if mb:
        raw = mb.group(1)
        inner = _is_collist(raw) if raw.startswith("[") else [_is_singlecol(raw)]
        by = inner
    ma = re.search(r"ascending\s*=\s*(True|False)", arg)
    if ma:
        asc = (ma.group(1) == "True")
    if not by or any(c is None for c in by):
        return None, None
    return by, (not asc)


def _groupby_special(code, tbl, suffix):
    """Handle the two common group-by-count chains."""
    # df.groupby('c').size().reset_index(name='count')
    m = re.fullmatch(
        r"\.groupby\(\s*'([^']+)'\s*\)\.size\(\)\.reset_index\(\s*name\s*=\s*'([^']+)'\s*\)",
        suffix)
    if m:
        key, nm = m.group(1), m.group(2)
        return f"{tbl}.group_by('{key}').agg(pl.len().alias('{nm}'))"
    # df.groupby('c').agg({ 'x': 'fn' }).reset_index()
    m = re.fullmatch(
        r"\.groupby\(\s*'([^']+)'\s*\)\.agg\(\{\s*'([^']+)'\s*:\s*'([^']+)'\s*\}\)\.reset_index\(\)",
        suffix)
    if m and m.group(3) in AGGS:
        key, col, fn = m.group(1), m.group(2), m.group(3)
        return f"{tbl}.group_by('{key}').agg(pl.col('{col}').{fn}())"
    # df.groupby('K').size().reset_index(name='N').query('N OP M')
    #   .sort_values(by='N', ascending=B).head(H)[['S']]  -> "most frequent group"
    m = re.fullmatch(
        r"\.groupby\(\s*'([^']+)'\s*\)\.size\(\)\.reset_index\(\s*name\s*=\s*'([^']+)'\s*\)"
        r"\.query\(\s*'([^']+?)\s*(>=|<=|>|<|==|!=)\s*(\d+)'\s*\)"
        r"\.sort_values\(\s*by\s*=\s*'([^']+)'\s*,\s*ascending\s*=\s*(True|False)\s*\)"
        r"\.head\(\s*(\d+)\s*\)\[\[\s*'([^']+)'\s*\]\]",
        suffix)
    if m:
        key, nm, qcol, op, num, sortc, asc, hn, selc = m.groups()
        desc = "False" if asc == "True" else "True"
        return (f"{tbl}.group_by('{key}').agg(pl.len().alias('{nm}'))"
                f".filter(pl.col('{qcol}') {op} {num}).sort('{sortc}', descending={desc})"
                f".head({hn}).select(['{selc}'])")
    return None


def to_polars(code):
    code = code.strip()
    m = re.match(r"^(result|count)\s*=\s*(.+)$", code, re.S)
    if not m:
        return None
    rhs = m.group(2).strip()
    mt = re.match(r"^([A-Za-z_]\w*)", rhs)
    if not mt:
        return None
    tbl = mt.group(1)
    suffix = rhs[mt.end():]

    gb = _groupby_special(code, tbl, suffix)
    if gb is not None:
        return f"result = {gb}"
    if ".groupby(" in suffix or ".query(" in suffix or ".merge(" in suffix \
            or ".pivot" in suffix or ".apply(" in suffix:
        return None

    toks = _tokenize_suffix(suffix)
    if toks is None:
        return None

    pipe = tbl
    i, n = 0, len(toks)
    while i < n:
        t = toks[i]
        if t[0] == "br":
            inner = t[1]
            cols = _is_collist(inner)
            single = _is_singlecol(inner)
            if cols is not None:
                pipe += ".select([" + ", ".join(f"'{c}'" for c in cols) + "])"
                i += 1
            elif single is not None:
                # column projection: fold into a following aggregation if present
                if i + 1 < n and toks[i + 1][0] == "dot" and toks[i + 1][1] in AGGS:
                    agg = toks[i + 1][1]
                    pipe += f".select(pl.col('{single}').{agg}())"
                    i += 2
                elif i + 1 < n and toks[i + 1][0] == "dot" and toks[i + 1][1] == "agg":
                    lst = toks[i + 1][2] or ""
                    fns = [f.strip().strip("'\"") for f in _split_top(lst.strip()[1:-1], ",")]
                    if lst.strip().startswith("[") and all(f in AGGS for f in fns) and fns:
                        exprs = ", ".join(f"pl.col('{single}').{f}().alias('{f}')" for f in fns)
                        pipe += f".select([{exprs}])"
                        i += 2
                    else:
                        return None
                elif i + 1 < n and toks[i + 1] == ("dot", "unique", ""):
                    pipe += f".select(pl.col('{single}').unique())"
                    i += 2
                else:
                    pipe += f".select(['{single}'])"
                    i += 1
            else:
                cp = _cond_to_polars(inner, tbl)
                if cp is None:
                    return None
                pipe += f".filter({cp})"
                i += 1
        else:  # dot
            name, arg = t[1], t[2]
            if name == "sort_values":
                by, desc = _sort_args(arg or "")
                if by is None:
                    return None
                if len(by) == 1:
                    pipe += f".sort('{by[0]}', descending={desc})"
                else:
                    cols = ", ".join(f"'{c}'" for c in by)
                    pipe += f".sort([{cols}], descending={desc})"
                i += 1
            elif name in AGGS and arg == "":
                # whole-frame aggregation (rare); wrap all columns' agg is ambiguous -> skip
                return None
            elif name == "shape":
                if i + 1 < n and toks[i + 1] == ("br", "0"):
                    pipe += ".height"
                    i += 2
                else:
                    return None
            elif name == "head":
                if arg and re.fullmatch(r"\d+", arg.strip()):
                    pipe += f".head({arg.strip()})"
                    i += 1
                else:
                    return None
            elif name == "drop_duplicates" and (arg is None or arg == ""):
                pipe += ".unique()"
                i += 1
            else:
                return None

    return "result = " + pipe if m.group(1) == "result" else "count = " + pipe


if __name__ == "__main__":
    tests = [
        "result = head[head['age'] > 56][['name']]",
        "count = head[head['age'] > 56].shape[0]",
        "result = department['budget_in_billions'].agg(['max', 'min'])",
        "result = poker_player.sort_values(by='earnings', ascending=False)[['money_rank']]",
        "result = farm[farm['total_horses'] > 5000]['working_horses'].mean()",
        "count = projects.shape[0]",
        "result = phone.groupby('carrier').size().reset_index(name='count')",
        "result = head[(head['age'] >= 10) & (head['age'] <= 15)][['name', 'born_state']]",
    ]
    for t in tests:
        print(f"{t}\n  -> {to_polars(t)}\n")
