"""Reproducible research prototype; run: python research.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).parent
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
SEED = 42

def load(name, **kwargs):
    return pd.read_csv(RAW / (name + '.csv.zip'), **kwargs)

def main():
    app = load('application_train')
    bureau = load('bureau', usecols=['SK_ID_CURR'])
    app = app.loc[~app.SK_ID_CURR.isin(bureau.SK_ID_CURR)].copy()
    prev = load('previous_application', usecols=['SK_ID_CURR', 'SK_ID_PREV', 'DAYS_DECISION', 'AMT_APPLICATION', 'AMT_CREDIT', 'NAME_CONTRACT_STATUS'])
    prev = prev.loc[(prev.DAYS_DECISION < 0) & prev.SK_ID_CURR.isin(app.SK_ID_CURR)].copy()
    prev['approved'] = (prev.NAME_CONTRACT_STATUS == 'Approved').astype(int)
    agg = prev.groupby('SK_ID_CURR').agg(prior_count=('SK_ID_PREV','size'), prior_recency=('DAYS_DECISION','max'), prior_credit_mean=('AMT_CREDIT','mean'), prior_applied_mean=('AMT_APPLICATION','mean'), prior_approval_rate=('approved','mean'))
    app = app.join(agg, on='SK_ID_CURR')
    # Application amounts describe the proposed loan and can encode the lender's prior decision.
    # Exclude them from PD features; use them only in the illustrative payoff scenario.
    cols = ['DAYS_BIRTH','DAYS_EMPLOYED','AMT_INCOME_TOTAL','CNT_CHILDREN','CNT_FAM_MEMBERS','NAME_INCOME_TYPE','NAME_EDUCATION_TYPE','NAME_FAMILY_STATUS','OCCUPATION_TYPE','REGION_RATING_CLIENT','REGION_POPULATION_RELATIVE','FLAG_OWN_CAR','FLAG_OWN_REALTY','EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3','prior_count','prior_recency','prior_credit_mean','prior_applied_mean','prior_approval_rate']
    X = app[cols].copy().replace([np.inf, -np.inf], np.nan)
    y = app.TARGET.astype(int)
    train, test = train_test_split(np.arange(len(app)), test_size=.2, stratify=y, random_state=SEED)
    fit, valid = train_test_split(train, test_size=.25, stratify=y.iloc[train], random_state=SEED)
    cats = X.select_dtypes(include='object').columns.tolist()
    nums = [c for c in cols if c not in cats]
    prep = ColumnTransformer([('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), nums), ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(handle_unknown='ignore')), cats)])
    models = {
      'logistic': make_pipeline(prep, LogisticRegression(max_iter=1000, random_state=SEED)),
      'xgboost': make_pipeline(prep, XGBClassifier(n_estimators=250, max_depth=3, learning_rate=.05, subsample=.8, colsample_bytree=.8, n_jobs=4, random_state=SEED, eval_metric='logloss')),
    }
    metrics = {}
    predictions = pd.DataFrame({'id': app.SK_ID_CURR.iloc[test].values, 'target': y.iloc[test].values})
    for name, model in models.items():
        model.fit(X.iloc[fit], y.iloc[fit])
        p = model.predict_proba(X.iloc[test])[:,1]
        predictions[name] = p
        metrics[name] = {'auc': roc_auc_score(y.iloc[test], p), 'brier': brier_score_loss(y.iloc[test], p), 'average_precision': average_precision_score(y.iloc[test], p)}
        print(name, metrics[name], flush=True)
    # Scenario, not realized lender profit: fixed margin and LGD on observed amount.
    amount = app.AMT_CREDIT.fillna(app.AMT_CREDIT.median()).to_numpy()
    payoff = np.where(y.to_numpy() == 0, .15 * amount, -.60 * amount)
    pd_model = models['xgboost']
    valid_p = pd_model.predict_proba(X.iloc[valid])[:,1]
    thresholds = np.unique(np.r_[0, valid_p, 1])
    order = np.argsort(valid_p)
    cum = np.cumsum(payoff[valid][order])
    best = np.argmax(np.r_[0, cum])
    cutoff = 0.0 if best == 0 else np.nextafter(valid_p[order][best-1], np.inf)
    test_p = predictions.xgboost.to_numpy()
    approve = test_p < cutoff
    metrics['scenario'] = {'margin': .15, 'loss_given_default': .60, 'validation_cutoff': float(cutoff), 'test_approval_rate': float(approve.mean()), 'test_simulated_profit': float(payoff[test][approve].sum()), 'approve_all_simulated_profit': float(payoff[test].sum())}
    # Predicted profit uses application-time features and observed historical credit amount.
    reg = make_pipeline(prep, XGBRegressor(n_estimators=250, max_depth=3, learning_rate=.05, subsample=.8, colsample_bytree=.8, n_jobs=4, random_state=SEED))
    reg.fit(X.iloc[fit], payoff[fit])
    vp = reg.predict(X.iloc[valid]); tp = reg.predict(X.iloc[test])
    idx = np.argsort(-vp); cumulative = np.cumsum(payoff[valid][idx]); k = int(np.argmax(np.r_[0, cumulative]))
    profit_cutoff = float('inf') if k == 0 else float(np.nextafter(vp[idx[k-1]], -np.inf))
    chosen = tp > profit_cutoff
    metrics['profit_regression'] = {'validation_cutoff': profit_cutoff, 'test_approval_rate': float(chosen.mean()), 'test_simulated_profit': float(payoff[test][chosen].sum())}
    predictions['simulated_payoff'] = payoff[test]
    predictions['profit_prediction'] = tp
    predictions['pd_approved'] = approve
    predictions['profit_approved'] = chosen
    predictions.to_csv(OUT / 'test_predictions.csv', index=False)
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2), flush=True)

if __name__ == '__main__':
    main()
