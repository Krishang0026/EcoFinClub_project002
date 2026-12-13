"""Run a fictional scenario with the saved no-external-score model."""
import argparse
import json
import numpy as np
import pandas as pd
import joblib
from research import OUT
from limit_policy import illustrative_limit

def score(features, monthly_obligations):
    bundle=joblib.load(OUT/'risk_model.joblib')
    if set(features)!=set(bundle['columns']):
        raise ValueError('Supply the fields in example_scenario.json. Use null for unavailable history.')
    income=features['AMT_INCOME_TOTAL']
    if income is None or not np.isfinite(income) or income<=0 or not np.isfinite(monthly_obligations) or monthly_obligations<0:
        raise ValueError('Annual income must be positive and monthly obligations nonnegative and finite.')
    for field in ['late_share','shortfall_share']:
        value=features[field]
        if value is not None and not 0<=value<=1:
            raise ValueError(f'{field} must be a fraction between zero and one.')
    row=pd.DataFrame([features],columns=bundle['columns'])
    x=bundle['preprocessor'].transform(row)
    p=float(bundle['model'].predict_proba(x)[0,1])
    calibrated=float(bundle['platt'].predict_proba([[np.log(p/(1-p))]])[0,1])
    return {'estimated_repayment_difficulty':calibrated,'scenario_limit':illustrative_limit(features['AMT_INCOME_TOTAL']/12,monthly_obligations,calibrated)}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('file',help='JSON with features and monthly_obligations in dataset currency units')
    args=parser.parse_args()
    with open(args.file,encoding='utf-8') as stream:
        print(json.dumps(score(**json.load(stream)),indent=2))
