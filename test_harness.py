"""Tests for how answers are scored. Run: python -m pytest test_harness.py"""
import pytest
import harness as H
from gen_data import verify

EMP = ("Table Name: employees (name (object), department (object), salary (int64), age (int64)) "
       "the question")
PHOTOS = "Table Name: photos (title (object), likes (int64), important (int64)) the question"


def score(gold, pred, inp=EMP):
    env, ordered = H.drop_sort_ties(H.build_env(H.parse_schema(inp), gold), gold)
    want = H.exec_pandas(env, gold)
    return H.same_answer(want, H.exec_polars(H.to_polars_env(env), pred), ordered)


SORT = "result = employees.sort_values(by='salary', ascending=False)[['name', 'salary']]"


@pytest.mark.parametrize("pred,ok", [
    ("result = employees.sort('salary', descending=True).select(['name', 'salary'])", True),
    ("result = employees.sort('salary', descending=True).select(['salary', 'name'])", True),   # column order is free
    ("result = employees.sort('salary').select(['name', 'salary'])", False),                   # wrong direction
    ("result = employees.select(['name', 'salary'])", False),                                  # never sorted
])
def test_sorted_questions_check_row_order(pred, ok):
    assert score(SORT, pred) is ok


def test_unsorted_questions_ignore_row_order():
    gold = "result = employees[employees['age'] > 40][['name', 'age']]"
    assert score(gold, "result = employees.filter(pl.col('age') > 40).select(['name', 'age']).reverse()")


def test_values_must_line_up_by_row():
    gold = "result = employees[['name', 'salary']]"
    assert not score(gold, "result = employees.select(pl.col('name'), pl.col('salary').reverse())")


MEAN = "result = employees[employees['age'] > 40]['salary'].mean()"
MEAN_PL = "result = employees.filter(pl.col('age') > 40).select(pl.col('salary').mean())"


@pytest.mark.parametrize("prefix", ["", "import polars as pl\n", "import polars as pl\n\n", "import polars\n"])
def test_importing_polars_is_not_wrong(prefix):
    assert score(MEAN, prefix + MEAN_PL)
    assert score(MEAN, prefix + MEAN_PL + "\nprint(result)")


def test_a_wrong_answer_with_an_import_is_still_wrong():
    assert not score(MEAN, "import polars as pl\n" + MEAN_PL.replace(">", "<"))


def test_names_that_look_unsafe_are_fine():
    gold = "result = photos[photos['important'] > 40][['title', 'likes']]"   # photos.filter contains "os."
    assert score(gold, "result = photos.filter(pl.col('important') > 40).select(['title', 'likes'])", PHOTOS)


@pytest.mark.parametrize("code", [
    "import os\nresult = 1", "from os import path\nresult = 1", "result = __import__('os')",
    "result = open('x')", "result = pl.read_csv('x')", "result = employees.write_csv('x')",
    "result = employees.__class__", "result = eval('1')", "import polars as pl; import os\nresult = 1",
])
def test_unsafe_code_is_refused(code):
    env = H.to_polars_env(H.build_env(H.parse_schema(EMP), MEAN))
    with pytest.raises((ValueError, NameError)):
        H.exec_polars(env, code)


@pytest.mark.parametrize("gold", [
    SORT, MEAN,
    "result = employees['salary'].agg(['min', 'max'])",
    "result = employees['department'].unique()",
    "result = employees.groupby('department').agg({'salary': 'max'}).reset_index()",
    "result = employees.groupby('department').size().reset_index(name='count')",
    "count = employees[employees['age'] > 40].shape[0]",
    "result = employees.sort_values(by=['department', 'salary'], ascending=True)[['name']].head(3)",
])
def test_translator_output_still_verifies(gold):
    pol, why = verify(EMP, gold)
    assert why == "ok", (why, pol)
    assert score(gold, pol)
