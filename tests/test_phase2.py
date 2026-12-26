import pandas as pd
from core.schema_detector import detect_schema, classify_dataset
from core.relationship_detector import detect_relationships

def test_schema_detects_id_and_numeric_measure():
    df = pd.DataFrame({"Customer_ID": [1, 2, 3], "Revenue": [10.0, 20.0, 30.0]})
    schema = detect_schema(df)
    roles = dict(zip(schema["column"], schema["semantic_role"]))
    assert roles["Customer_ID"] == "identifier"
    assert roles["Revenue"] == "revenue"

def test_relationship_candidate_between_customer_tables():
    datasets = {
        "Orders": pd.DataFrame({"Customer ID": [1, 1, 2, 3]}),
        "Customers": pd.DataFrame({"Customer ID": [1, 2, 3]})
    }
    result = detect_relationships(datasets, min_overlap=0.5)
    assert not result.empty
    assert "Customer ID" in result.iloc[0]["left_column"]

def test_dataset_classification():
    df = pd.DataFrame({"Order ID": [1, 2], "Order Date": ["2026-01-01", "2026-01-02"], "Sales": [10, 20]})
    result = classify_dataset(df)
    assert result["primary_type"] == "Transaction"
