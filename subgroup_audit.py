"""Exploratory test-set subgroup diagnostics; no group-specific policies."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss
from research import load, OUT, SEED

app=load('application_train')
bureau=load('bureau',usecols=['SK_ID_CURR'])
app=app.loc[~app.SK_ID_CURR.isin(bureau.SK_ID_CURR)].copy()
prev=load('previous_application',usecols=['SK_ID_CURR','DAYS_DECISION'])
prev=prev.loc[prev.DAYS_DECISION < 0]
app=app.join(prev.groupby('SK_ID_CURR').size().rename('history'),on='SK_ID_CURR')
app['history']=app.history.fillna(0)
_,test=train_test_split(np.arange(len(app)),test_size=.2,stratify=app.TARGET,random_state=SEED)
test_app=app.iloc[test].reset_index(drop=True)
p=pd.read_csv(OUT/'ablation_predictions.csv')
assert np.array_equal(test_app.TARGET.to_numpy(),p.target.to_numpy())
test_app['prediction']=p['both']
test_app['history_band']=pd.cut(test_app.history,[-1,0,1,3,float('inf')],labels=['0','1','2-3','4+'])
rows=[]
for attribute in ['CODE_GENDER','history_band']:
    for label,g in test_app.groupby(attribute,observed=True):
        if len(g)<50 or g.TARGET.nunique()<2: continue
        rows.append({'attribute':attribute,'group':str(label),'n':len(g),'defaults':int(g.TARGET.sum()),'auc':roc_auc_score(g.TARGET,g.prediction),'brier':brier_score_loss(g.TARGET,g.prediction),'mean_prediction':g.prediction.mean(),'observed_rate':g.TARGET.mean(),'approval_at_20pct':(g.prediction<.2).mean(),'approval_nondefault_at_20pct':(g.loc[g.TARGET==0,'prediction']<.2).mean()})
pd.DataFrame(rows).to_csv(OUT/'subgroups.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))

# Detect installment records containing multiple payment rows; row-level shortfall
# does not necessarily mean the installment remained unpaid.
cols=['SK_ID_CURR','SK_ID_PREV','NUM_INSTALMENT_VERSION','NUM_INSTALMENT_NUMBER','DAYS_INSTALMENT','DAYS_ENTRY_PAYMENT','AMT_INSTALMENT','AMT_PAYMENT']
ids=set(app.SK_ID_CURR)
parts=[]
for chunk in pd.read_csv('data/raw/installments_payments.csv.zip',usecols=cols,chunksize=500000):
    chunk=chunk.loc[chunk.SK_ID_CURR.isin(ids) & (chunk.DAYS_INSTALMENT<0) & (chunk.DAYS_ENTRY_PAYMENT<0)]
    parts.append(chunk)
pay=pd.concat(parts,ignore_index=True)
keys=['SK_ID_CURR','SK_ID_PREV','NUM_INSTALMENT_VERSION','NUM_INSTALMENT_NUMBER']
groups=pay.groupby(keys,dropna=False).size()
audit={'filtered_payment_rows':len(pay),'installment_keys':len(groups),'installments_with_multiple_rows':int((groups>1).sum()),'rows_in_multirow_installments':int(groups[groups>1].sum()),'missing_amount_payment':int(pay.AMT_PAYMENT.isna().sum()),'missing_amount_installment':int(pay.AMT_INSTALMENT.isna().sum()),'note':'Multirow installment events mean row-level shortfall is not an installment-level unpaid rate.'}
(OUT/'payment_quality.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print(json.dumps(audit,indent=2))
