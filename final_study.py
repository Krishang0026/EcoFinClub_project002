"""Run the final experiments after ablations.py creates the local feature table."""
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBClassifier, XGBRegressor
from research import OUT, RAW
from limit_policy import illustrative_limit

def cutoff(score, payoff):
    # Test each attainable threshold once, keeping tied borrowers together.
    sums = pd.Series(payoff).groupby(np.asarray(score)).sum().sort_index(ascending=False).cumsum()
    return sums.idxmax() if sums.max() > 0 else np.inf

def interval(values):
    rng = np.random.default_rng(2026)
    return np.quantile([rng.choice(values,len(values)).mean() for _ in range(1200)], [.025,.975])

def estimator(regression=False):
    cls = XGBRegressor if regression else XGBClassifier
    return cls(n_estimators=160,max_depth=3,learning_rate=.05,n_jobs=4,random_state=42)

def matrix(frame, cols):
    cats = frame[cols].select_dtypes(exclude='number').columns.tolist()
    return ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats),
                              ('num','passthrough',[c for c in cols if c not in cats])])

def split(y, seed):
    train,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=seed)
    fit,val=train_test_split(train,test_size=.25,stratify=y[train],random_state=seed)
    return fit,val,test

def main():
    a=pd.read_pickle(OUT/'study_frame.pkl')
    y=a.TARGET.to_numpy()
    amount=a.AMT_CREDIT.to_numpy()
    base='DAYS_BIRTH DAYS_EMPLOYED AMT_INCOME_TOTAL CNT_CHILDREN CNT_FAM_MEMBERS NAME_INCOME_TYPE NAME_EDUCATION_TYPE NAME_FAMILY_STATUS OCCUPATION_TYPE REGION_RATING_CLIENT REGION_POPULATION_RELATIVE FLAG_OWN_CAR FLAG_OWN_REALTY'.split()
    history=['prior_count','payment_rows','late_share','shortfall_share']
    cols=base+history
    fit,val,test=split(y,42)
    cal,tune=train_test_split(val,test_size=.5,stratify=y[val],random_state=13)
    prep=matrix(a,cols).fit(a.iloc[fit])
    X=prep.transform(a)
    model=estimator().fit(X[fit],y[fit])
    pd_raw=model.predict_proba(X)[:,1]
    iso=IsotonicRegression(out_of_bounds='clip').fit(pd_raw[cal],y[cal])
    log_odds=np.log(pd_raw/(1-pd_raw)).reshape(-1,1)
    platt=LogisticRegression().fit(log_odds[cal],y[cal])
    calibrated=platt.predict_proba(log_odds)[:,1]
    joblib.dump({'columns':cols,'preprocessor':prep,'model':model,'platt':platt},OUT/'risk_model.joblib')
    calibration=[]
    for name,p in [('raw',pd_raw),('Platt',calibrated),('isotonic',iso.predict(pd_raw))]:
        calibration.append(dict(method=name,auc=roc_auc_score(y[test],p[test]),brier=brier_score_loss(y[test],p[test]),mean_pd=p[test].mean(),observed=y[test].mean(),approval=(p[test]<.2).mean(),fixed_cutoff_payoff=np.mean((p[test]<.2)*amount[test]*np.where(y[test],-.6,.15))))
    pd.DataFrame(calibration).to_csv(OUT/'final_calibration.csv',index=False)
    rows=[]
    # Contract size and margin are known in each hypothetical offer.
    # Vary the margin using pre-application history with both signs represented.
    signal=np.where(a.prior_count.fillna(0)>=3,1.,-1.)
    for spread in [0,.06,.12]:
        margin=.15+spread*signal
        for loss in [.4,.6,.8]:
            payoff=amount*np.where(y==1,-loss,margin)
            policy_X=np.column_stack([X,amount,margin])
            reg=estimator(True).fit(policy_X[fit],payoff[fit])
            weights=np.abs(payoff[fit])
            weighted=estimator().fit(policy_X[fit],1-y[fit],sample_weight=weights/weights.mean())
            scores={'PD':-pd_raw,'PD with contract terms':amount*((1-calibrated)*margin-calibrated*loss),
                    'profit regression':reg.predict(policy_X),'cost weighted':weighted.predict_proba(policy_X)[:,1]}
            decisions={name:s[test]>=cutoff(s[tune],payoff[tune]) for name,s in scores.items()}
            decisions['approve all']=np.ones(len(test),dtype=bool)
            for name,d in decisions.items():
                delta=(d.astype(int)-decisions['PD'].astype(int))*payoff[test]
                lo,hi=interval(delta)
                terms_delta=(d.astype(int)-decisions['PD with contract terms'].astype(int))*payoff[test]
                terms_lo,terms_hi=interval(terms_delta)
                rows.append(dict(spread=spread,loss=loss,method=name,approval=d.mean(),payoff_per_applicant=np.mean(d*payoff[test]),difference=delta.mean(),lower=lo,upper=hi,difference_vs_terms=terms_delta.mean(),terms_lower=terms_lo,terms_upper=terms_hi))
    pd.DataFrame(rows).to_csv(OUT/'final_profit.csv',index=False)
    robustness=[]
    for seed in [42,71,109]:
        f,_,t=split(y,seed)
        for variant in ['standard','min_due','merged_version','history_only','application_only']:
            selected={'standard':cols,'history_only':history,'application_only':base}.get(variant,base+['prior_count']+[c+'_'+variant for c in history[1:]])
            pipeline=make_pipeline(matrix(a,selected),estimator()).fit(a.iloc[f],y[f])
            pred=pipeline.predict_proba(a.iloc[t])[:,1]
            robustness.append(dict(seed=seed,variant=variant,auc=roc_auc_score(y[t],pred),brier=brier_score_loss(y[t],pred)))
    pd.DataFrame(robustness).to_csv(OUT/'final_robustness.csv',index=False)
    groups=[]
    for attribute,labels in [('gender',a.CODE_GENDER),('prior applications',pd.cut(a.prior_count.fillna(0),[-1,0,1,3,np.inf],labels=['0','1','2-3','4+']))]:
        for label in labels.iloc[test].unique():
            ix=test[labels.iloc[test].to_numpy()==label]
            if len(ix)<50: continue
            approved=calibrated[ix]<.2
            lo,hi=interval(approved)
            groups.append(dict(attribute=attribute,group=label,n=len(ix),auc=roc_auc_score(y[ix],calibrated[ix]),approval=approved.mean(),lower=lo,upper=hi,good_approval=approved[y[ix]==0].mean(),predicted=calibrated[ix].mean(),observed=y[ix].mean()))
    pd.DataFrame(groups).to_csv(OUT/'final_groups.csv',index=False)
    cases=[(30000,d,p) for d in [0,3000,7000] for p in [.08,.15,.22]]
    pd.DataFrame([(*c,illustrative_limit(*c)) for c in cases],columns=['monthly_income','obligations','pd','illustrative_limit']).to_csv(OUT/'limit_scenarios.csv',index=False)
    external()

def external():
    lc=pd.read_csv(RAW/'lendingclub_sample.csv').drop_duplicates('id')
    lc=lc[lc.loan_status.isin(['Fully Paid','Charged Off'])].sort_values('issue_d')
    months=sorted(lc.issue_d.unique())
    early,late=np.quantile(np.arange(len(months)),[.6,.8]).astype(int)
    f=lc.issue_d<months[early]
    v=(lc.issue_d>=months[early])&(lc.issue_d<months[late])
    t=lc.issue_d>=months[late]
    cols=['loan_amnt','term','int_rate','annual_inc','fico_range_low','purpose','home_ownership']
    X=matrix(lc,cols).fit(lc[f]).transform(lc)
    payoff=(lc.total_pymnt-lc.loan_amnt-lc.collection_recovery_fee).to_numpy()
    y=(lc.loan_status=='Charged Off').astype(int)
    rows=[]
    for name,score in [('PD',-estimator().fit(X[f],y[f]).predict_proba(X)[:,1]),('profit regression',estimator(True).fit(X[f],payoff[f]).predict(X)),('approve all',np.ones(len(lc)))]:
        d=score[t]>=cutoff(score[v],payoff[v]) if name!='approve all' else np.ones(t.sum(),bool)
        if name=='PD': reference=d.copy()
        diff=(d.astype(int)-reference.astype(int))*payoff[t]
        lo,hi=interval(diff)
        rows.append(dict(method=name,fit=f.sum(),validation=v.sum(),test=t.sum(),approval=d.mean(),cash_per_applicant=np.mean(d*payoff[t]),difference=diff.mean(),lower=lo,upper=hi))
    pd.DataFrame(rows).to_csv(OUT/'lendingclub.csv',index=False)

if __name__=='__main__':
    main()
