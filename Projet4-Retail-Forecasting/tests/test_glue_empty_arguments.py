"""Reproduit le lanceur Glue qui omet les valeurs optionnelles vides."""

import argparse
import ast
from pathlib import Path

import pytest

from infra.aws import workflows


@pytest.mark.parametrize("script,flag", [("import_csv.py", "SET"),
                                        ("import_csv.py", "MAPPING"),
                                        ("etl_spark.py", "SALES_SOURCE")])
@pytest.mark.parametrize("value", [None, "", "__NONE__"])
def test_glue_optional_empty_values_survive_argument_parser(script, flag, value):
    path = Path(__file__).parents[1] / "infra/glue" / script
    tree = ast.parse(path.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "resolve_args")
    def resolve(argv, names):
        parser = argparse.ArgumentParser()
        for name in names:
            parser.add_argument("--" + name, required=True)
        return vars(parser.parse_args(argv[1:]))
    namespace = {"getResolvedOptions": resolve}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    argv = ["script.py", "--" + flag]
    if value is not None:
        argv.append(value)
    argv += ["--BUCKET", "test", "--JOB_NAME", "job"]
    if script == "import_csv.py":
        argv += ["--SOURCE", "s3://test/uploads/train.csv"]
    assert namespace["resolve_args"](argv)[flag] == ""


def test_workflow_never_sends_empty_static_glue_values():
    for instance in (None, "i-test"):
        graph = workflows.csv_definition("training", "s3://b/code", "s3://b/bootstrap", instance)
        for state in graph["States"].values():
            if state.get("Resource", "").endswith("glue:startJobRun.sync"):
                assert "" not in state["Parameters"]["Arguments"].values()
        assert '"constants": "__NONE__"' in __import__('json').dumps(graph["States"]["Defaults"]["Result"])


def test_workflow_refuses_missing_bucket(monkeypatch):
    """Sans bucket, aucun chemin ``s3:///…`` ne doit être produit."""
    from dataclasses import replace

    import pytest

    monkeypatch.setattr(workflows, "SETTINGS", replace(workflows.SETTINGS, bucket=""))
    with pytest.raises(ValueError, match="S3_BUCKET"):
        workflows.csv_definition("training", "s3://b/code", "s3://b/bootstrap")
    with pytest.raises(ValueError, match="S3_BUCKET"):
        workflows.definition("training", "s3://b/code", "s3://b/bootstrap")
