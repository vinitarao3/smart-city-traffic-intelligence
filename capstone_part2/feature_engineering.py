#!/usr/bin/env python
# coding: utf-8

# # Part 2 – Feature Engineering
# 
# **Student Name:** Vinita Arikala
# 
# ### Objective
# 
# To transform the cleaned traffic dataset into
# machine learning-ready features using NumPy
# and Pandas, including temporal features,
# weather encoding, numerical scaling and
# data-driven congestion classification.

# In[1]:


# Import required libraries

import pandas as pd
import numpy as np
import logging
import sys
from pathlib import Path

# Define project directory
BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)

# Define file paths
INPUT_PATH = BASE_DIR / "cleaned_traffic.csv"
OUTPUT_PATH = BASE_DIR / "featured_traffic.csv"
LOG_PATH = BASE_DIR / "pipeline.log"

# Create module-level logger
logger = logging.getLogger(__name__)

# Configure logging when running independently
if __name__ == "__main__":

    logging.basicConfig(
        level=logging.DEBUG if "--debug" in sys.argv
        else logging.INFO,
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
        ],
        force=True
    )


# In[2]:


# Load cleaned traffic dataset

df = pd.read_csv(
    INPUT_PATH,
    keep_default_na=False,
    parse_dates=["date_time"]
)

# Log dataset shape before feature engineering
logger.info(
    "Dataset shape before feature engineering: "
    "%d rows and %d columns",
    df.shape[0],
    df.shape[1]
)

# Preview dataset in Jupyter
if "ipykernel" in sys.modules:
    display(df.head())
    display(df.shape)


# ## 2.1 Time-Based Feature Engineering
# 
# Time-based features are extracted from the date_time
# column to identify hourly, weekly and seasonal traffic
# patterns. These features help machine learning models
# understand variations in traffic demand.

# In[3]:


# Create time-based features

df["hour"] = df["date_time"].dt.hour

df["day_of_week"] = df["date_time"].dt.dayofweek

df["month"] = df["date_time"].dt.month

df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

logger.info(
    "Time-based features created successfully"
)

# Display results in Jupyter
if "ipykernel" in sys.modules:

    display(df[[
        "date_time",
        "hour",
        "day_of_week",
        "month",
        "is_weekend"
    ]].head())

    display(df.shape)


# In[4]:


# Cyclical encoding
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

# Holiday indicator
df["is_holiday"] = (
    df["holiday"].ne("None")
    .groupby(df["date_time"].dt.date)
    .transform("max").astype(int)
)

# Weather indicators
SEVERE_WEATHER = ["Thunderstorm", "Squall", "Snow"]

df["is_severe_weather"] = (
    df["weather_main"].isin(SEVERE_WEATHER).astype(int)
)

df["is_low_visibility"] = (
    df["weather_main"]
    .isin(["Fog", "Mist", "Haze", "Smoke"])
    .astype(int)
)

# One-hot encoding
weather_encoded = pd.get_dummies(
    df["weather_main"], prefix="weather", dtype=int
)

df[weather_encoded.columns] = weather_encoded

# Scale two continuous variables
for col in ["temp", "clouds_all"]:
    df[col + "_scaled"] = (
        (df[col] - df[col].mean()) / df[col].std()
    )

# Congestion classification using quartiles
q1, q2, q3 = df["traffic_volume"].quantile(
    [0.25, 0.5, 0.75]
).values

logger.debug(
    "Quartile thresholds: %s, %s, %s", q1, q2, q3
)

df["congestion_category"] = pd.cut(
    df["traffic_volume"],
    bins=[-np.inf, q1, q2, q3, np.inf],
    labels=["Low", "Medium", "High", "Severe"]
)

# Proxy accident-risk label required for Part 3
df["high_risk"] = (
    df["congestion_category"].isin(["High", "Severe"]) &
    (
        (df["is_severe_weather"] == 1) |
        (df["is_low_visibility"] == 1)
    )
).astype(int)

# Mandatory logging
logger.info(
    "Dataset shape after feature engineering: "
    "%d rows and %d columns", *df.shape
)

# Save engineered dataset
df.to_csv(OUTPUT_PATH, index=False)

logger.info("Featured dataset saved to %s", OUTPUT_PATH)

if "ipykernel" in sys.modules:
    display(df.shape)
    display(df["congestion_category"].value_counts())


# In[ ]:




