import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def relativize(df):
    """Strip the repo root from string columns so saved CSVs hold repo-relative paths, not machine paths."""
    import pandas as pd

    return df.apply(lambda c: c.str.replace(ROOT + os.sep, "", regex=False) if pd.api.types.is_string_dtype(c) else c)
