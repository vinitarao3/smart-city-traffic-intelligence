"""Optional verification of held-out errors using the submitted model."""
from pathlib import Path
import logging
import joblib
import pandas as pd

logger = logging.getLogger(__name__)
BASE = Path(__file__).resolve().parent

def main():
    df = pd.read_csv(BASE.parent / 'capstone_part2' / 'featured_traffic.csv',
                     parse_dates=['date_time'], keep_default_na=False)
    test = df.loc[df.date_time >= '2018-01-01'].copy()
    model = joblib.load(BASE / 'Random_Forest_Regressor.joblib')
    test['error'] = (model.predict(test[list(model.feature_names_in_)])
                     - test.traffic_volume).abs()
    groups = test.groupby(['is_weekend', 'weather_main']).error.agg(
        records='size', mae='mean')
    groups.to_csv(BASE / 'subgroup_errors.csv')
    logger.info('Saved subgroup_errors.csv for %d rows. Overall MAE %.4f',
                len(test), test.error.mean())

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(module)s %(message)s')
    main()
