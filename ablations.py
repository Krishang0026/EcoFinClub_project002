"""Compare pre-application behavioral and external-score feature blocks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBClassifier
from research import load, OUT, SEED

app = load('application_train')
bureau = load('bureau', usecols=['SK_ID_CURR'])
app = app.loc[~app.SK_ID_CURR.isin(bureau.SK_ID_CURR)].copy()
prev = load('previous_application', usecols=['SK_ID_CURR','SK_ID_PREV','DAYS_DECISION'])
prev = prev.loc[(prev.DAYS_DECISION < 0) & prev.SK_ID_CURR.isin(app.SK_ID_CURR)]
counts = prev.groupby('SK_ID_CURR').size().rename('prior_count')
pieces = []
columns = ['SK_ID_CURR','SK_ID_PREV','NUM_INSTALMENT_VERSION','NUM_INSTALMENT_NUMBER','DAYS_INSTALMENT','DAYS_ENTRY_PAYMENT','AMT_INSTALMENT','AMT_PAYMENT']
for chunk in pd.read_csv(Path('data/raw/installments_payments.csv.zip'), usecols=columns, chunksize=500000):
    chunk = chunk.loc[chunk.SK_ID_PREV.isin(prev.SK_ID_PREV) & chunk.SK_ID_CURR.isin(app.SK_ID_CURR)]
    # Both scheduled and actual dates must precede the current application.
    chunk = chunk.loc[(chunk.DAYS_INSTALMENT < 0) & (chunk.DAYS_ENTRY_PAYMENT < 0)].copy()
    pieces.append(chunk)
payments = pd.concat(pieces, ignore_index=True)
keys = ['SK_ID_CURR','SK_ID_PREV','NUM_INSTALMENT_VERSION','NUM_INSTALMENT_NUMBER']
payments['paid_on_time'] = payments.AMT_PAYMENT.where(payments.DAYS_ENTRY_PAYMENT <= payments.DAYS_INSTALMENT, 0)
installments = payments.groupby(keys, dropna=False).agg(due=('AMT_INSTALMENT','max'), paid=('AMT_PAYMENT','sum'), on_time=('paid_on_time','sum'), due_day=('DAYS_INSTALMENT','max'))
# A due date must be in the past. Amounts recorded before application are
# summed across partial-payment rows; no future payment is included.
installments['shortfall'] = (installments.paid + 0.01 < installments.due).astype(int)
installments['late'] = (installments.on_time + 0.01 < installments.due).astype(int)
features = installments.reset_index().groupby('SK_ID_CURR').agg(payment_rows=('late','size'), late_share=('late','mean'), shortfall_share=('shortfall','mean'))
app = app.join(counts, on='SK_ID_CURR').join(features, on='SK_ID_CURR')
for group_keys, rule, label in [(keys, 'min', 'min_due'), (keys[:2]+keys[3:], 'max', 'merged_version')]:
    alt = payments.groupby(group_keys).agg(due=('AMT_INSTALMENT',rule), paid=('AMT_PAYMENT','sum'), on_time=('paid_on_time','sum'))
    alt['late'] = alt.on_time + .01 < alt.due
    alt['shortfall'] = alt.paid + .01 < alt.due
    block = alt.groupby(level=0).agg(payment_rows=('late','size'), late_share=('late','mean'), shortfall_share=('shortfall','mean'))
    app = app.join(block.add_suffix('_'+label), on='SK_ID_CURR')
base = ['DAYS_BIRTH','DAYS_EMPLOYED','AMT_INCOME_TOTAL','CNT_CHILDREN','CNT_FAM_MEMBERS','NAME_INCOME_TYPE','NAME_EDUCATION_TYPE','NAME_FAMILY_STATUS','OCCUPATION_TYPE','REGION_RATING_CLIENT','REGION_POPULATION_RELATIVE','FLAG_OWN_CAR','FLAG_OWN_REALTY']
behavior = ['prior_count','payment_rows','late_share','shortfall_share']
external = ['EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3']
y = app.TARGET.astype(int)
app.to_pickle(OUT/'study_frame.pkl')
train, test = train_test_split(np.arange(len(app)), test_size=.2, stratify=y, random_state=SEED)
fit, valid = train_test_split(train, test_size=.25, stratify=y.iloc[train], random_state=SEED)
results = {}
predictions = pd.DataFrame({'target': y.iloc[test].to_numpy()})
for name, cols in {'base':base, 'behavior':base+behavior, 'external':base+external, 'both':base+behavior+external}.items():
    X = app[cols].replace([np.inf,-np.inf],np.nan)
    cats = X.select_dtypes(include='object').columns.tolist()
    nums = [c for c in cols if c not in cats]
    prep = ColumnTransformer([('num',SimpleImputer(strategy='median', add_indicator=True),nums), ('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),cats)])
    model = make_pipeline(prep, XGBClassifier(n_estimators=250,max_depth=3,learning_rate=.05,subsample=.8,colsample_bytree=.8,n_jobs=4,random_state=SEED,eval_metric='logloss'))
    model.fit(X.iloc[fit], y.iloc[fit])
    p = model.predict_proba(X.iloc[test])[:,1]
    predictions[name] = p
    results[name] = {'auc':roc_auc_score(y.iloc[test],p), 'brier':brier_score_loss(y.iloc[test],p)}
    print(name, results[name], flush=True)
rng = np.random.default_rng(SEED)
for left,right in [('behavior','base'),('both','external')]:
    diff=[]
    for _ in range(1000):
        ix=rng.integers(0,len(test),len(test)); q=predictions.iloc[ix]
        diff.append(roc_auc_score(q.target,q[left])-roc_auc_score(q.target,q[right]))
    results[left+'_minus_'+right+'_auc_ci'] = np.quantile(diff,[.025,.975]).tolist()
results['sample']={'no_bureau':len(app), 'with_preapplication_installments':int(app.payment_rows.notna().sum()),'payment_rows':len(payments),'installments':len(installments)}
OUT.mkdir(exist_ok=True)
(OUT/'ablations.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
predictions.to_csv(OUT/'ablation_predictions.csv',index=False)
print(json.dumps(results,indent=2))
