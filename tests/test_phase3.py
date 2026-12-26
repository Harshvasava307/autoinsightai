import pandas as pd
from engines import (
    AnalysisResult,
    aggregate_numeric,
    analyze_distributions,
    build_crosstab,
    build_pivot,
    compute_correlations,
    compute_statistics,
    detect_outliers,
    group_aggregate,
    monthly_trend,
    run_full_analysis,
)


def _sample_sales_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Order ID": [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112],
            "Order Date": [
                "2026-01-05", "2026-01-12", "2026-01-20", "2026-02-02",
                "2026-02-15", "2026-02-22", "2026-03-04", "2026-03-11",
                "2026-03-19", "2026-04-03", "2026-04-14", "2026-04-25",
            ],
            "State": ["CA", "CA", "NY", "TX", "CA", "NY", "TX", "CA", "NY", "TX", "CA", "NY"],
            "Category": ["SUV", "Sedan", "SUV", "Coupe", "SUV", "Sedan", "Coupe", "SUV", "Sedan", "Coupe", "SUV", "Luxury"],
            "Product": [
                "BMW X5", "BMW 330i", "BMW X5", "BMW M4",
                "BMW X5", "BMW 330i", "BMW M4", "BMW X3",
                "BMW 530i", "BMW M4", "BMW X5", "BMW i7",
            ],
            "Quantity": [1, 2, 1, 1, 2, 3, 1, 2, 1, 2, 1, 1],
            "Price": [65000, 45000, 66000, 78000, 64000, 46000, 79000, 52000, 58000, 80000, 65000, 290000],
            "Sales": [65000, 90000, 66000, 78000, 128000, 138000, 79000, 104000, 58000, 160000, 65000, 290000],
        }
    )


def test_statistics_engine_computes_all_metrics():
    df = _sample_sales_df()
    stats_df = compute_statistics(df)
    assert not stats_df.empty
    for col in (
        "mean", "median", "mode", "variance", "std_dev",
        "min", "q1", "q3", "max", "iqr", "skewness", "kurtosis",
    ):
        assert col in stats_df.columns
    price_row = stats_df[stats_df["column"] == "Price"].iloc[0]
    assert price_row["mode"] == 65000.0
    assert price_row["std_dev"] > 0
    assert price_row["skewness"] is not None
    assert price_row["kurtosis"] is not None


def test_aggregation_and_monthly_trends():
    df = _sample_sales_df()
    overall = aggregate_numeric(df)
    assert "Sales" in set(overall["column"])
    # Identifier column should be excluded from measure aggregations.
    assert "Order ID" not in set(overall["column"])

    by_state = group_aggregate(df, "State", "Sales", agg="sum")
    assert by_state.iloc[0]["State"] == "NY"
    assert by_state.iloc[0]["sum"] == 552000.0
    assert round(by_state["share_pct"].sum(), 1) == 100.0

    trend = monthly_trend(df, "Order Date", "Sales", agg="sum")
    assert list(trend["period"]) == ["2026-01", "2026-02", "2026-03", "2026-04"]


def test_distributions_and_percentiles():
    df = _sample_sales_df()
    dist = analyze_distributions(df, bins=5)
    assert not dist["percentiles_table"].empty
    assert "Price" in dist["numeric"]
    freq = dist["numeric"]["Price"]["frequency"]
    assert int(freq["count"].sum()) == len(df)
    assert "State" in dist["categorical"]
    assert int(dist["categorical"]["State"]["count"].sum()) == len(df)


def test_outlier_detection_flags_unusual_price():
    df = _sample_sales_df()
    result = detect_outliers(df)
    price_summary = result["summary"][result["summary"]["column"] == "Price"].iloc[0]
    assert price_summary["iqr_outliers"] >= 1
    assert price_summary["zscore_outliers"] >= 1
    assert not result["observations"].empty
    assert (result["observations"]["value"] == 290000.0).any()


def test_correlation_engine_pearson_and_spearman():
    df = _sample_sales_df()
    result = compute_correlations(df)
    assert not result["pearson_matrix"].empty
    assert not result["spearman_matrix"].empty
    pairs = result["pairs"]
    price_sales = pairs[
        ((pairs["variable_1"] == "Price") & (pairs["variable_2"] == "Sales"))
        | ((pairs["variable_1"] == "Sales") & (pairs["variable_2"] == "Price"))
    ]
    assert not price_sales.empty
    assert price_sales.iloc[0]["pearson_r"] > 0.7
    assert price_sales.iloc[0]["spearman_rho"] is not None


def test_cross_analysis_crosstab_and_pivot():
    df = _sample_sales_df()
    ct = build_crosstab(df, "State", "Category")
    assert "Total" in ct.columns
    assert int(ct.loc[ct["State"] == "Total", "Total"].iloc[0]) == len(df)

    pv = build_pivot(df, "State", "Category", "Sales", aggfunc="sum")
    assert "Total" in pv.columns
    assert float(pv.loc[pv["State"] == "Total", "Total"].iloc[0]) == float(df["Sales"].sum())


def test_unified_analysis_result_handles_full_and_edge_cases():
    df = _sample_sales_df()
    result = run_full_analysis(df, dataset_name="BMW Sales")
    assert isinstance(result, AnalysisResult)
    assert result.highlights
    as_dict = result.to_dict()
    assert set(as_dict.keys()) >= {
        "statistics", "aggregations", "distributions",
        "outliers", "correlations", "cross_analysis", "highlights",
    }
    assert "BMW Sales" in result.summary_text()

    # Edge cases: empty & single-row constant datasets must not crash.
    empty_res = run_full_analysis(pd.DataFrame(), dataset_name="Empty")
    assert empty_res.warnings

    const_df = pd.DataFrame({"ID": [1, 2, 3, 4], "Price": [100.0, 100.0, 100.0, 100.0], "City": ["A", "A", "A", "A"]})
    const_res = run_full_analysis(const_df, dataset_name="Constant")
    assert const_res.statistics.loc[const_res.statistics["column"] == "Price", "std_dev"].iloc[0] == 0.0
    assert const_res.outliers["summary"].loc[0, "iqr_outliers"] == 0
    assert const_res.outliers["summary"].loc[0, "zscore_outliers"] == 0
