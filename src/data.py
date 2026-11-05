"""Load the monthly energy consumption data."""
import pandas as pd

# Short names used throughout, mapped to the column names in the raw CSV
COLUMNS = {
    "Gas": "Gas Consumption (tons)",
    "Electricity": "Electricity Consumption (MWh)",
    "Water": "Water Consumption (tons)",
}
UNITS = {"Gas": "tons", "Electricity": "MWh", "Water": "tons"}


def load_data(path):
    """Return a DataFrame with one column per series and a monthly (month start) index."""
    df = pd.read_csv(path)
    # Dates are day/month/year, always on the first of the month
    df["DATE"] = pd.to_datetime(df["DATE"], format="%d/%m/%Y")
    df = df.set_index("DATE").asfreq("MS")
    return df.rename(columns={raw: short for short, raw in COLUMNS.items()})
