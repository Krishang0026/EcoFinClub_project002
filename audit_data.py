"""Audit Home Credit's no-bureau segment without modifying the raw files."""
from pathlib import Path
import pandas as pd

RAW = Path(__file__).parent / 'data' / 'raw'
app = pd.read_csv(RAW / 'application_train.csv.zip', usecols=['SK_ID_CURR', 'TARGET'])
bureau = pd.read_csv(RAW / 'bureau.csv.zip', usecols=['SK_ID_CURR'])
previous = pd.read_csv(RAW / 'previous_application.csv.zip', usecols=['SK_ID_CURR', 'DAYS_DECISION'])
app['bureau_record'] = app.SK_ID_CURR.isin(bureau.SK_ID_CURR)
app['prior_application'] = app.SK_ID_CURR.isin(previous.loc[previous.DAYS_DECISION < 0, 'SK_ID_CURR'])
print('Application rows:', len(app), 'unique IDs:', app.SK_ID_CURR.nunique())
print('Target missing:', app.TARGET.isna().sum())
print('\nBy bureau record:')
print(app.groupby('bureau_record').TARGET.agg(['size', 'sum', 'mean']).to_string())
print('\nNo bureau record, by prior application:')
print(app.loc[~app.bureau_record].groupby('prior_application').TARGET.agg(['size', 'sum', 'mean']).to_string())
print('\nPrevious decisions on/after current application:', (previous.DAYS_DECISION >= 0).sum())
