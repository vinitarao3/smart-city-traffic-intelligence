#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import logging
import sys
from pathlib import Path

BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)

logger = logging.getLogger(__name__)

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(module)s - %(message)s",
        handlers=[
            logging.FileHandler(BASE_DIR / "pipeline.log"),
            logging.StreamHandler()
        ],
        force=True
    )

    df = pd.read_csv(
        BASE_DIR / "featured_traffic.csv",
        keep_default_na=False
    )

    logger.info("Featured dataset loaded successfully")

    # Function to save and log figures
    def save_figure(filename):
        path = BASE_DIR / filename
        plt.tight_layout()
        plt.savefig(path, dpi=300, bbox_inches="tight")
        logger.info("Figure saved successfully: %s", path)

        if "ipykernel" in sys.modules:
            plt.show()

        plt.close()

    # Visualisation 1: Hourly Traffic Demand
    hourly = df.groupby("hour")["traffic_volume"].mean()

    plt.figure(figsize=(10, 5))
    plt.plot(hourly.index, hourly.values,
             marker="o", color="steelblue")

    plt.title("Average Traffic Volume by Hour")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Traffic Volume")
    plt.xticks(range(24))
    plt.grid(alpha=0.3)

    save_figure("hourly_traffic.png")

    # Visualisation 2: Weekday vs Weekend
    weekend = df.groupby(
        "is_weekend"
    )["traffic_volume"].mean()

    plt.figure(figsize=(8, 5))
    plt.bar(
        ["Weekday", "Weekend"],
        weekend.reindex([0, 1]).values,
        color=["steelblue", "orange"]
    )

    plt.title("Weekday vs Weekend Traffic")
    plt.ylabel("Average Traffic Volume")

    save_figure("weekday_weekend.png")

    # Visualisation 3: Weather Impact
    weather = df.groupby(
        "weather_main"
    )["traffic_volume"].mean().sort_values()

    plt.figure(figsize=(10, 6))
    plt.barh(weather.index, weather.values, color="teal")

    plt.title("Average Traffic Volume by Weather")
    plt.xlabel("Average Traffic Volume")
    plt.ylabel("Weather Condition")

    save_figure("weather_traffic.png")

    logger.info("All three visualisations completed")


# ## Interpretation of Visualisations
# 
# 1. Hourly Traffic Demand  
# Traffic peaks around 4 PM, indicating increased afternoon
# commuting demand. Traffic management resources should be
# prioritised during peak periods.
# 
# 2. Weekday vs Weekend Traffic  
# Average weekday traffic is approximately 3,533 vehicles,
# compared with 2,571 vehicles on weekends. Weekend periods
# may offer opportunities for road maintenance.
# 
# 3. Weather Impact  
# Cloudy conditions record the highest average traffic,
# while squall conditions record the lowest. However, the
# limited number of squall observations reduces the
# reliability of this comparison.
# 
