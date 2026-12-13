"""Exploratory equal-opportunity sensitivity at fixed simulated economics."""
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from final_study import OUT, split, estimator, interval

a=pd.read_pickle(OUT/'study_frame.pkl')
y=a.TARGET.to_numpy()
fit,val,test=split(y,42)
_,val=train_test_split(val,test_size=.5,stratify=y[val],random_state=13)
bundle=joblib.load(OUT/'risk_model.joblib')
X=bundle['preprocessor'].transform(a)
p=bundle['model'].predict_proba(X)[:,1]
g=a.CODE_GENDER.to_numpy()
pay=a.AMT_CREDIT.to_numpy()*np.where(y,-.6,.15)
names=bundle['preprocessor'].get_feature_names_out()
from xgboost import DMatrix
contributions=bundle['model'].get_booster().predict(DMatrix(X[test]),pred_contribs=True)
assert np.allclose(contributions.sum(axis=1),bundle['model'].get_booster().predict(DMatrix(X[test]),output_margin=True),atol=2e-5)
pd.DataFrame({'feature':names,'mean_absolute_log_odds_contribution':np.abs(contributions[:,:-1]).mean(axis=0)}).sort_values('mean_absolute_log_odds_contribution',ascending=False).to_csv(OUT/'tree_shap.csv',index=False)
pd.DataFrame({'feature':names,'importance':bundle['model'].feature_importances_}).sort_values('importance',ascending=False).to_csv(OUT/'model_importance.csv',index=False)
seg=p.copy()
for group in ['F','M']:
    f=fit[g[fit]==group]
    seg[g==group]=estimator().fit(X[f],y[f]).predict_proba(X[g==group])[:,1]

def candidates(scores,ix,group):
    ids=ix[g[ix]==group]
    return [(t,(scores[ids[y[ids]==0]]<t).mean(),pay[ids][scores[ids]<t].sum()) for t in np.r_[0,np.quantile(scores[ids],np.linspace(0,1,41)),1]]

rows=[]
for name,scores in [('pooled',p),('segmented',seg)]:
    pairs=[(f,m) for f in candidates(scores,val,'F') for m in candidates(scores,val,'M')]
    for tolerance in [0,.025,.05,.1,1]:
        f,m=max((pair for pair in pairs if abs(pair[0][1]-pair[1][1])<=tolerance),key=lambda pair:pair[0][2]+pair[1][2])
        decision=scores[test]<np.where(g[test]=='F',f[0],m[0])
        rates=[decision[(g[test]==group)&(y[test]==0)].mean() for group in ['F','M']]
        lo,hi=interval(decision*pay[test])
        rows.append(dict(model=name,validation_gap_cap=tolerance,test_good_approval_gap=rates[0]-rates[1],approval=decision.mean(),payoff_per_applicant=(decision*pay[test]).mean(),lower=lo,upper=hi))
pd.DataFrame(rows).to_csv(OUT/'group_policy_sensitivity.csv',index=False)
