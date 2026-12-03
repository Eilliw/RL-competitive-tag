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
