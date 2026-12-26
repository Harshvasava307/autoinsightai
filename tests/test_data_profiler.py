import pandas as pd
from core.data_profiler import profile_dataframe

def test_profile_contains_dimensions_and_quartiles():
    df = pd.DataFrame({"sales": [10, 20, 30, 40], "region": ["A", "A", "B", "B"]})
    result = profile_dataframe(df, "sample")
    assert "Rows:" in result
    assert "Q1 (25%)" in result
    assert "IQR:" in result
