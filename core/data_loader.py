from pathlib import Path
import pandas as pd

SUPPORTED_SUFFIXES = {".csv", ".xlsx", ".xls"}

def load_files(paths):
    """
    Load CSV files and every worksheet in Excel workbooks.
    Returns {display_name: pandas.DataFrame}.
    """
    datasets = {}
    for raw_path in paths:
        path = Path(raw_path)
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            continue

        if suffix == ".csv":
            df = pd.read_csv(path, low_memory=False)
            datasets[_unique_name(datasets, path.stem)] = df
        else:
            # Each worksheet is kept as its own dataset in Phase 1.
            workbook = pd.ExcelFile(path)
            for sheet_name in workbook.sheet_names:
                df = pd.read_excel(workbook, sheet_name=sheet_name)
                base_name = f"{path.stem} — {sheet_name}"
                datasets[_unique_name(datasets, base_name)] = df

    if not datasets:
        raise ValueError("No supported CSV or Excel datasets could be loaded.")
    return datasets

def _unique_name(existing, candidate):
    name = candidate
    counter = 2
    while name in existing:
        name = f"{candidate} ({counter})"
        counter += 1
    return name
