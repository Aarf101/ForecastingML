"""Exécute la règle Glue sur un adaptateur pandas, sans service ni runtime Spark."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest


class Column:
    def __init__(self, name):
        self.name = name

    def desc_nulls_last(self):
        return self

    def __eq__(self, value):
        return lambda df: df[self.name] == value

    def __gt__(self, value):
        return lambda df: df[self.name] > value


class WindowSpec:
    @staticmethod
    def partitionBy(*keys):
        return WindowSpec(keys)

    def __init__(self, keys):
        self.keys = list(keys)

    def orderBy(self, column):
        self.column = column.name
        return self


class Rank:
    def over(self, window):
        return lambda df: df.groupby(window.keys, dropna=False)[window.column].rank(
            ascending=False, method='dense', na_option='bottom')


class Frame:
    def __init__(self, data):
        self.data = data

    def withColumn(self, name, expression):
        return Frame(self.data.assign(**{name: expression(self.data)}))

    def filter(self, expression):
        return Frame(self.data.loc[expression(self.data)])

    def drop(self, name):
        return Frame(self.data.drop(columns=name))

    def dropDuplicates(self, columns):
        return Frame(self.data.drop_duplicates(subset=columns))

    def groupBy(self, *keys):
        return SimpleNamespace(count=lambda: Frame(
            self.data.groupby(list(keys), dropna=False).size().reset_index(name='count')))

    def limit(self, size):
        return Frame(self.data.head(size))

    def count(self):
        return len(self.data)

    def orderBy(self, *keys):
        return Frame(self.data.sort_values(list(keys)))


@pytest.mark.parametrize('timestamp', [None, '2024-01-02T10:00:00Z'])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('conflict', [False, True])
def test_glue_latest_ties_are_checked_before_selecting_a_winner(timestamp, reverse, conflict):
    path = Path(__file__).parents[1] / 'infra/glue/etl_spark.py'
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name == 'deduplicate_latest']
    key = {'date': '2024-01-01', 'store_id': 'S01', 'item_id': 'I001'}
    rows = [{**key, 'units': 5, 'event_time': timestamp},
            {**key, 'units': 50 if conflict else 5, 'event_time': timestamp}]
    data = pd.DataFrame(rows[::-1] if reverse else rows)
    data['event_time'] = pd.to_datetime(data.event_time, utc=True)
    namespace = {'Window': WindowSpec, 'F': SimpleNamespace(col=Column, dense_rank=Rank),
                 'SCHEMA': dict.fromkeys(data.columns)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    if conflict:
        with pytest.raises(ValueError, match='événements contradictoires'):
            namespace['deduplicate_latest'](Frame(data))
    else:
        result = namespace['deduplicate_latest'](Frame(data))
        assert result.data.units.tolist() == [5]
