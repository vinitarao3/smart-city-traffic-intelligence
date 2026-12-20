#!/usr/bin/env python
# coding: utf-8

# NUS Capstone Project
# Smart City Traffic Intelligence
# Part 2 - Data Processing Pipeline

# In[13]:


import pandas as pd
import numpy as np
import logging
import sys
from pathlib import Path


# Define project directories
BASE_DIR = Path.cwd()

DATA_PATH = (
    BASE_DIR.parent
    / "data"
    / "Metro_Interstate_Traffic_Volume.csv"
)

LOG_PATH = BASE_DIR / "pipeline.log"

# Create module-level logger
logger = logging.getLogger(__name__)


# Configure logging
def configure_logging():

    log_level = (
        logging.DEBUG
        if "--debug" in sys.argv
        else logging.INFO
    )

    logging.basicConfig(
        level=log_level,
        format=(
            "%(asctime)s - %(levelname)s - "
            "%(module)s - %(message)s"
        ),
        handlers=[
            logging.FileHandler(
                LOG_PATH,
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ]
    )


# In[14]:


# Load the raw dataset
def load_data(file_path):

    logger.info("Starting data loading process")

    df = pd.read_csv(
        file_path,
        keep_default_na=False,
        na_values=[""]
    )

    logger.info(
        "Dataset loaded successfully: "
        "%d rows and %d columns",
        df.shape[0],
        df.shape[1]
    )

    return df


# In[15]:


# Validate dataset schema
def validate_schema(df):

    logger.info("Starting schema validation")

    expected_columns = [
        "holiday",
        "temp",
        "rain_1h",
        "snow_1h",
        "clouds_all",
        "weather_main",
        "weather_description",
        "date_time",
        "traffic_volume"
    ]

    missing_columns = [
        column for column in expected_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Dataset is empty")

    logger.info(
        "Schema validation successful. "
        "All required columns are present."
    )

    return df


# In[16]:


# Standardise categorical values
def standardise_categories(df):

    logger.info("Starting categorical data standardisation")

    categorical_columns = [
        "holiday",
        "weather_main",
        "weather_description"
    ]

    for column in categorical_columns:

        original = df[column].copy()

        # Remove unnecessary spaces
        df[column] = (
            df[column]
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

        # Standardise text formatting
        if column == "weather_main":
            df[column] = df[column].str.capitalize()

        elif column == "weather_description":
            df[column] = df[column].str.lower()

        elif column == "holiday":
            df[column] = df[column].str.title()

        # Count modified records
        modified = (
            original.fillna("") != df[column].fillna("")
        ).sum()

        if modified > 0:
            logger.warning(
                "%d rows modified in %s due to "
                "inconsistent formatting",
                modified,
                column
            )
        else:
            logger.info(
                "No formatting changes required in %s",
                column
            )

    logger.info("Categorical standardisation completed")

    return df


# In[17]:


# Handle missing categorical values
def handle_missing_values(df):

    logger.info("Checking for missing values")

    categorical_columns = [
        "holiday",
        "weather_main",
        "weather_description"
    ]

    for column in categorical_columns:

        missing = (
            df[column].isna() |
            df[column].eq("")
        )

        missing_count = missing.sum()

        if missing_count > 0:

            df.loc[missing, column] = "Unknown"

            logger.warning(
                "%d missing values in %s "
                "replaced with Unknown",
                missing_count,
                column
            )

        else:
            logger.info(
                "No missing values found in %s",
                column
            )

    # Identify remaining missing values
    remaining_missing = df.isna().sum()

    logger.info(
        "Remaining missing values: %d",
        remaining_missing.sum()
    )

    return df


# In[18]:


# Parse and validate date and time
def validate_datetime(df):

    logger.info("Starting date and time validation")

    # Convert date_time into datetime format
    df["date_time"] = pd.to_datetime(
        df["date_time"],
        errors="coerce"
    )

    # Identify invalid dates
    invalid_dates = df["date_time"].isna().sum()

    if invalid_dates > 0:

        df = df.dropna(
            subset=["date_time"]
        ).copy()

        logger.warning(
            "%d rows removed due to invalid "
            "or missing date and time",
            invalid_dates
        )

    else:
        logger.info(
            "All date and time values are valid"
        )

    # Sort records chronologically
    df = df.sort_values(
        by="date_time",
        kind="stable"
    ).reset_index(drop=True)

    logger.info(
        "Date and time validation completed"
    )

    return df


# In[19]:


# Identify and remove duplicate records
def remove_duplicates(df):

    logger.info("Starting duplicate record validation")

    # Count exact duplicate records
    duplicate_count = df.duplicated().sum()

    if duplicate_count > 0:

        df = df.drop_duplicates().reset_index(drop=True)

        logger.warning(
            "%d duplicate rows removed due to "
            "identical records",
            duplicate_count
        )

    else:
        logger.info("No duplicate records found")

    logger.info(
        "Dataset shape after duplicate removal: "
        "%d rows and %d columns",
        df.shape[0],
        df.shape[1]
    )

    return df


# In[20]:


# Handle numerical outliers and missing values
def handle_outliers(df):

    logger.info("Starting outlier detection")

    # Define acceptable ranges for sensor readings
    valid_ranges = {
        "temp": (200, 340),
        "rain_1h": (0, 300),
        "snow_1h": (0, 300),
        "clouds_all": (0, 100)
    }

    for column, (lower, upper) in valid_ranges.items():

        # Convert values into numeric format
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        # Identify invalid and missing values
        invalid = (
            (df[column] < lower) |
            (df[column] > upper) |
            df[column].isna()
        )

        invalid_count = invalid.sum()

        if invalid_count > 0:

            # Exclude invalid values before calculating median
            df.loc[invalid, column] = np.nan

            # Calculate monthly median
            monthly_median = df.groupby(
                df["date_time"].dt.month
            )[column].transform("median")

            # Replace invalid values
            df[column] = df[column].fillna(
                monthly_median
            )

            # Fallback if monthly median is unavailable
            df[column] = df[column].fillna(
                df[column].median()
            )

            if df[column].isna().any():
                raise ValueError(
                    f"No valid readings available for {column}"
                )

            logger.warning(
                "%d invalid or missing values in %s "
                "imputed using monthly median with "
                "overall median fallback",
                invalid_count,
                column
            )

        else:
            logger.info(
                "No outliers detected in %s",
                column
            )

    logger.info("Outlier treatment completed")

    return df


# In[21]:


# Validate traffic volume
def validate_traffic_volume(df):

    logger.info("Starting traffic volume validation")

    # Convert traffic volume to numeric
    df["traffic_volume"] = pd.to_numeric(
        df["traffic_volume"],
        errors="coerce"
    )

    # Identify missing, negative or infinite values
    invalid = (
        df["traffic_volume"].isna() |
        (df["traffic_volume"] < 0) |
        ~np.isfinite(df["traffic_volume"])
    )

    invalid_count = invalid.sum()

    if invalid_count > 0:

        df = df.loc[~invalid].copy()

        logger.warning(
            "%d rows removed due to invalid "
            "or missing traffic volume",
            invalid_count
        )

    else:
        logger.info(
            "All traffic volume values are valid"
        )

    logger.info(
        "Traffic volume validation completed"
    )

    return df


# In[8]:


import pandas as pd
import numpy as np
import logging
import sys
from pathlib import Path


# In[22]:


# Test the data cleaning pipeline in Jupyter

if __name__ == "__main__" and "ipykernel" in sys.modules:

    configure_logging()

    df = load_data(DATA_PATH)

    df = validate_schema(df)

    df = standardise_categories(df)

    df = handle_missing_values(df)

    df = validate_datetime(df)

    df = remove_duplicates(df)

    df = handle_outliers(df)

    df = validate_traffic_volume(df)

    display(df.head())

    display(df.shape)

    display(df.isnull().sum())


# In[23]:


# Save cleaned dataset
def save_cleaned_data(df):

    output_path = BASE_DIR / "cleaned_traffic.csv"

    df.to_csv(output_path, index=False)

    logger.info(
        "Cleaned dataset saved successfully to %s",
        output_path
    )

    logger.info(
        "Final cleaned dataset: %d rows and %d columns",
        df.shape[0],
        df.shape[1]
    )


# In[24]:


# Save and verify cleaned dataset in Jupyter

if __name__ == "__main__" and "ipykernel" in sys.modules:

    save_cleaned_data(df)

    display(pd.read_csv(
        BASE_DIR / "cleaned_traffic.csv"
    ).shape)


# In[25]:


# Main execution function
def main():

    configure_logging()

    try:

        logger.info("Traffic data pipeline started")

        # Step 1: Load dataset
        df = load_data(DATA_PATH)

        # Step 2: Validate schema
        df = validate_schema(df)

        # Step 3: Standardise categorical values
        df = standardise_categories(df)

        # Step 4: Handle missing values
        df = handle_missing_values(df)

        # Step 5: Validate date and time
        df = validate_datetime(df)

        # Step 6: Remove duplicate records
        df = remove_duplicates(df)

        # Step 7: Handle outliers
        df = handle_outliers(df)

        # Step 8: Validate traffic volume
        df = validate_traffic_volume(df)

        # Step 9: Save cleaned dataset
        save_cleaned_data(df)

        logger.info(
            "Traffic data pipeline completed successfully"
        )

        return 0

    except Exception as error:

        logger.error(
            "Pipeline failed: %s",
            error,
            exc_info=True
        )

        return 1


# Execute pipeline
if __name__ == "__main__":
    if "ipykernel" in sys.modules:
        main()
    else:
        sys.exit(main())


# In[ ]:




