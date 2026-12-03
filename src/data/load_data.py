import pandas as pd
import os

def load_csv_data(file_path: str) -> pd.DataFrame:
    """
    Loads CSV data into a pandas DataFrame.

    Args:
        file_path (str): Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    df = pd.read_csv(file_path)
    
    print(f"Loaded  {file_path} | Shape: file:{df.shape}")
    
    return df;

def load_excel_data(
    file_path: str, sheet_name: str | None = None, header: int = 0
) -> pd.DataFrame:
    """
    Load Excel data into a pandas DataFrame.

    Args:
        file_path (str): Path to the Excel file.
        sheet_name(str): Sheet name from Excel
        header (int): Row (0-indexed) to use for the column labels.

    Returns:
        pd.DataFrame: Loaded dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    df = pd.read_excel(file_path, sheet_name=sheet_name, header=header)
    
    print(f"Loaded  {file_path} | Shape: file:{df.shape}")
    
    return df