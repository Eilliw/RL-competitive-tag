"""Scripts that use multiprocessing must be import-safe: macOS/Windows start Pool workers with 'spawn',
which re-imports the script in every worker. Importing must not run the script."""
import importlib.util
import os
import sys

import pytest

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


@pytest.mark.parametrize("name", ["eval", "tournament"])
def test_importing_a_script_does_not_run_it(name, monkeypatch):
    monkeypatch.syspath_prepend(SCRIPTS)
    monkeypatch.setattr(sys, "argv", [f"{name}.py", "--run", "/nonexistent"])
    spec = importlib.util.spec_from_file_location(f"_import_check_{name}", os.path.join(SCRIPTS, f"{name}.py"))
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_eval_csvs_have_no_absolute_paths():
    import glob
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for p in glob.glob(os.path.join(root, "results", "eval", "*.csv")):
        text = open(p).read()
        assert root not in text and "/Users/" not in text and "/home/" not in text, p


def test_relativize_strips_repo_root_from_string_columns():
    import os
    import sys

    import pandas as pd

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import _path

    df = pd.DataFrame({"spec": [os.path.join(_path.ROOT, "results", "runs", "a.pt"), "flee"], "n": [1, 2]})
    out = _path.relativize(df)
    assert list(out.spec) == [os.path.join("results", "runs", "a.pt"), "flee"]
    assert list(out.n) == [1, 2]
