"""Phase 3 Statistical & Analytical Engine package."""

from engines.analysis_engine import AnalysisResult, analyze_workspace, run_full_analysis
from engines.aggregation_engine import (
    aggregate_numeric,
    group_aggregate,
    monthly_trend,
    run_aggregations,
)
from engines.correlation_engine import compute_correlations
from engines.cross_analysis_engine import (
    build_crosstab,
    build_pivot,
    run_cross_analysis,
)
from engines.distribution_engine import (
    analyze_distributions,
    categorical_distribution,
    numeric_distribution,
)
from engines.outlier_engine import (
    detect_outliers,
    detect_outliers_iqr,
    detect_outliers_zscore,
)
from engines.statistics_engine import compute_statistics, summarize_column
from engines.ml_opportunity_detector import (
    MLOpportunity,
    detect_ml_opportunities,
    opportunities_to_dataframe,
)
from engines.ml_pipeline import ExperimentResult, run_auto_ml, run_ml_experiment
from engines.prediction_engine import predict_records
from engines.regression_engine import run_regression
from engines.classification_engine import run_classification
from engines.clustering_engine import run_clustering
from engines.anomaly_engine import (
    BusinessAnomaly,
    anomalies_to_dataframe,
    detect_business_anomalies,
)
from engines.insights_engine import Insight, InsightBriefing, generate_insights
from engines.qa_engine import QAResponse, answer_question, suggest_questions

__all__ = [
    "AnalysisResult",
    "analyze_workspace",
    "run_full_analysis",
    "compute_statistics",
    "summarize_column",
    "aggregate_numeric",
    "group_aggregate",
    "monthly_trend",
    "run_aggregations",
    "numeric_distribution",
    "categorical_distribution",
    "analyze_distributions",
    "detect_outliers",
    "detect_outliers_iqr",
    "detect_outliers_zscore",
    "compute_correlations",
    "build_crosstab",
    "build_pivot",
    "run_cross_analysis",
    "MLOpportunity",
    "detect_ml_opportunities",
    "opportunities_to_dataframe",
    "ExperimentResult",
    "run_ml_experiment",
    "run_auto_ml",
    "run_regression",
    "run_classification",
    "run_clustering",
    "predict_records",
    "BusinessAnomaly",
    "anomalies_to_dataframe",
    "detect_business_anomalies",
    "Insight",
    "InsightBriefing",
    "generate_insights",
    "QAResponse",
    "answer_question",
    "suggest_questions",
]
