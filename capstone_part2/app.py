#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import logging
import sys
from pathlib import Path
from datetime import datetime

BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)

logger = logging.getLogger(__name__)


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(module)s - %(message)s",
        handlers=[
            logging.FileHandler(BASE_DIR / "pipeline.log"),
            logging.StreamHandler()
        ],
        force=True
    )

    try:
        args = sys.argv[1:]

        logger.info("Command invoked: %s", args)

        df = pd.read_csv(
            BASE_DIR / "featured_traffic.csv",
            parse_dates=["date_time"],
            keep_default_na=False
        )

        # Command 1: Identify peak traffic hours
        if args == ["peak"]:

            result = df.groupby(
                "hour"
            )["traffic_volume"].mean().nlargest(5)

            print("Top 5 peak traffic hours")
            print(result.round(2))

        # Command 2: Compare weekday and weekend
        elif args == ["compare"]:

            result = df.groupby(
                "is_weekend"
            )["traffic_volume"].mean()

            result.index = result.index.map({
                0: "Weekday",
                1: "Weekend"
            })

            print("Weekday vs Weekend Traffic")
            print(result.round(2))

        # Command 3: Search by date
        elif len(args) == 2 and args[0] == "date":

            selected_date = datetime.strptime(
                args[1], "%Y-%m-%d"
            ).date()

            filtered = df[
                df["date_time"].dt.date == selected_date
            ]

            if filtered.empty:
                raise ValueError("No records available for this date")

            result = filtered.groupby(
                "hour"
            )["traffic_volume"].mean()

            print("Traffic for", selected_date)
            print(result.round(2))

        else:
            raise ValueError(
                "Use peak, compare or date YYYY-MM-DD"
            )

        logger.info("Command executed successfully")
        return 0

    except (ValueError, OSError, KeyError) as error:

        logger.error("Application error: %s", error)
        return 1


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    sys.exit(main())


# In[ ]:




