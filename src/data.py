import pandas as pd


# Function 1: Read orders dataset
def read_orders(path):
    """
    Reads the orders CSV file and returns a DataFrame.
    """
    df = pd.read_csv(path)
    return df


# Function 2: Read tickets dataset
def read_tickets(path):
    """
    Reads the tickets CSV file and returns a DataFrame.
    """
    df = pd.read_csv(path)
    return df


# Function 3: Audit orders dataset
def audit_orders(df):
    """
    Audits the orders dataset.

    Returns:
    - Dataset shape
    - Data types of all columns
    - Missing values per column
    - Number of fully duplicated rows
    - Descriptive statistics of numeric columns
    """

    audit = {
        "shape": df.shape,
        "data_types": df.dtypes,
        "missing_values": df.isnull().sum(),
        "duplicate_rows": df.duplicated().sum(),
        "describe": df.describe()
    }

    return audit
def clean_orders(df):
    df = df.drop_duplicates()#remove duplicates
    
    #convert order_date to datetime
    df["order_date"] = pd.to_datetime(
        df["order_date"], format="%d-%m-%Y"
    )
    #fill missing value with median
    df["restaurant_rating"] = df["restaurant_rating"].fillna(4.1)
    df["customer_age"] = df["customer_age"].fillna(41.0)

    Q1 = df["order_value_inr"].quantile(0.25)
    Q3 = df["order_value_inr"].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df["is_high_value_order"] = (
    (df["order_value_inr"] < lower_bound) |
    (df["order_value_inr"] > upper_bound))
    return df