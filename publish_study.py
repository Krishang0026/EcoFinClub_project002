"""Render the research report, ten-slide briefing, figures and public summary."""
from pathlib import Path
from html import escape
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from research import OUT

dest=Path(__file__).parent/'report'
dest.mkdir(exist_ok=True)
def table(name):
    return pd.read_csv(OUT/(name+'.csv'))
profit=table('final_profit')
ab=json.loads((OUT/'ablations.json').read_text())
plt.style.use('seaborn-v0_8-whitegrid')
fig,ax=plt.subplots(figsize=(8,4))
for loss,g in profit[profit.method=='profit regression'].groupby('loss'):
    ax.plot(g.spread*100,g.difference,marker='o',label=f'{loss:.0%} loss')
    ax.fill_between(g.spread*100,g.lower,g.upper,alpha=.12)
ax.axhline(0,color='black',lw=1)
ax.set(xlabel='Margin spread around 15% (percentage points)',ylabel='Simulated gain per applicant',title='Profit regression compared with default ranking')
ax.legend()
fig.tight_layout()
fig.savefig(dest/'profit.png',dpi=160)
plt.close(fig)
fig,ax=plt.subplots(figsize=(8,3.5))
names=['base','behavior','external','both']
ax.barh(['Application','+ behavior','+ external scores','+ both'],[ab[n]['auc'] for n in names],color='#21786e')
ax.set(xlim=(.5,.78),xlabel='Held-out AUC',title='Repayment history adds signal across feature sets')
for i,n in enumerate(names): ax.text(ab[n]['auc']+.002,i,f"{ab[n]['auc']:.3f}",va='center')
fig.tight_layout()
fig.savefig(dest/'risk.png',dpi=160)
plt.close(fig)

def grid(df):
    return df.to_html(index=False,border=0,float_format=lambda v:f'{v:,.3f}')
def figtag(name):
    from base64 import b64encode
    data=b64encode((dest/(name+'.png')).read_bytes()).decode('ascii')
    return f'<img src="data:image/png;base64,{data}" alt="{name} experiment results">'
mid=profit[(profit.loss==.6)&(profit.spread==.12)]
lc=table('lendingclub')
sections=[
('Credit without bureau history','Can a lender use its own repayment records to rank risk, and when does predicting profit improve approvals? A Home Credit study of 44,020 applicants, with a separate LendingClub cash-flow check.','The strongest empirical result is the additional predictive value of observed repayment behavior. The economic result depends on how margins and losses are assigned.'),
('Who enters the study?','Of 307,511 labeled Home Credit applicants, 44,020 have no bureau-table match and 4,457 show repayment difficulty. Among them, 41,322 have usable historical installment records.','A missing bureau record can coexist with extensive Home Credit borrowing. The study observes outcomes among originated loans. Generalization to first-time borrowers, rejected applicants, or an Indian payments platform requires additional data.'),
('What information helps?',figtag('risk'),'The four matched XGBoost comparisons use application and regional information, prior applications and installments, and three opaque external scores. Conditional on the fitted models, the paired 95% bootstrap interval for adding behavior is 0.015–0.041 AUC without external scores and 0.011–0.027 with them. Original logistic and boosted baselines used a different history block.'),
('How stable is the risk result?',grid(table('final_robustness').pivot(index='variant',columns='seed',values='auc').reset_index()),'Three stratified random splits were fitted independently. History-only AUC fell below the guide’s 0.70 benchmark. Minimum versus maximum due amount produced identical AUC at reported precision. Combining schedule versions changed AUC by less than 0.002. Fully unobserved missed installments remain outside the feature denominator.'),
('When does profit training help?',figtag('profit'),'For historical amount A, repaying earns A times margin and default loses A times loss rate. We assign the higher margin to applicants with at least three prior applications and the lower margin to others. The nine scenarios cross margins of 15% ± 0, 6 or 12 percentage points with losses of 40%, 60% or 80%. Bands are paired 95% test-borrower bootstrap intervals conditional on the fit and validation cutoff.'),
('Which part of the gain comes from terms?',grid(mid[['method','approval','payoff_per_applicant','difference']]),'At 3% and 27% margins with 60% loss, passing known terms into the expected-payoff formula captures most of the improvement over a single default cutoff. The regressor’s incremental edge over this stronger comparator is small in point estimate. With fixed margins the profit difference at 60% loss includes zero. Under positive margins and losses, the sign of simulated payoff is exactly the repayment label, so a separate unweighted sign classifier duplicates the repayment classification task.'),
('Do calibrated probabilities change decisions?',grid(table('final_calibration')),'The final policy model omits external scores. We fit on 60%, reserve 10% for calibration and 10% for choosing thresholds, and evaluate on 20%. Platt scaling preserves ranking here. Isotonic ties slightly reduce AUC. At the illustrative 20% cutoff, neither recalibrator improves Brier score or simulated payoff on this split.'),
('Who receives different decisions?',grid(table('final_groups')[['attribute','group','n','auc','approval','good_approval']]),'Approval among borrowers who repay differs across groups. The history bands show no monotone AUC improvement. The separate group-policy table compares pooled and group-specific fits across five validation constraints on approval among non-defaulters. Test gaps can exceed the validation cap. These exploratory gaps depend on past loan selection and on the cutoff.'),
('Does the result carry to observed cash flows?',grid(lc[['method','test','approval','cash_per_applicant','difference']]),'A public third-party LendingClub sample contains 1,000 resolved loans. Splitting by origination month yields 461 for fitting, 390 for threshold selection and 149 for evaluation. Cash equals total payments minus original loan amount and collection recovery fee, before discounting, funding and servicing costs. Assuming original amount equals funded principal adds uncertainty. Only two test loans pass the regression cutoff. The sample has FICO information, selective resolution and overlapping loan lifetimes across vintages. This comparison has limited precision and external validity.'),
('What can a credit limit express?',grid(table('limit_scenarios').fillna('Review')),'The illustrative calculator reserves 20% of monthly income for total debt payments, subtracts existing obligations and converts remaining capacity at a 10% monthly payment factor. Risk below 10% receives the full candidate limit, risk from 10% to below 20% receives half, and higher risk goes to review. The cap is 100,000 dataset currency units. These assumptions can be stress-tested. Validating the amount requires outcomes under different offered limits.')]
css='body{font:18px/1.48 system-ui;color:#172d3c;max-width:1080px;margin:3em auto;padding:0 2em}h1,h2{color:#155d57}section{margin:3em 0}table{border-collapse:collapse;font-size:.82em}td,th{padding:.36em .65em;border-bottom:1px solid #ddd;text-align:right}img{max-width:100%;max-height:45vh}small{color:#526671}@media print{section{break-inside:avoid}}'
def section(i,item):
    heading,body,note=item
    return f'<section id="s{i}"><h2>{escape(heading)}</h2>{body}<p>{escape(note)}</p></section>'
parts=[section(i,item) for i,item in enumerate(sections,1)]
head='<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Credit without bureau history</title>'
sources='<p>Sources: <a href="https://www.nber.org/papers/w33208">Chioda et al.</a>, <a href="https://www.kaggle.com/competitions/home-credit-default-risk/data">Home Credit</a>, <a href="https://github.com/BrielleCS/LendingClub-Loan-Portfolio-Analysis/blob/main/data/accepted_loans_sample.csv">LendingClub sample</a>.</p>'
contrast=mid[mid.method=='profit regression'].iloc[0]
appendix='<h2>Methods and interpretation</h2>'
appendix+='<p>For each risk estimate p, margin m, loss fraction l and proposed amount A, expected payoff is A[(1−p)m−pl]. With constant m and l, the break-even probability is m/(m+l). When the terms vary by contract, even two applicants with equal estimated risk can have different expected payoffs. This comparison gives the risk model access to the same economic inputs as the payoff regressor.</p>'
appendix+=f'<p>In the widest-spread scenario at 60% loss, the direct regression gain over the contract-aware rule was {contrast.difference_vs_terms:,.0f} units per applicant. Its paired 95% interval was [{contrast.terms_lower:,.0f}, {contrast.terms_upper:,.0f}]. Intervals across the scenario grid are exploratory and unadjusted for multiple comparisons.</p>'
appendix+='<h3>Group-policy experiment</h3>'+grid(table('group_policy_sensitivity'))
appendix+='<p>Each validation search maximizes hypothetical payoff subject to a specified gap in approval among borrowers who repaid. The rows show the resulting test gap and payoff. Approval differences alone cannot identify discrimination or the outcomes of previously rejected borrowers.</p>'
appendix+='<h3>Which features influenced the deployed research score?</h3>'+grid(table('tree_shap').head(8))
appendix+='<p>Average absolute TreeSHAP values summarize contributions to log odds across the test applicants. Correlated predictors and the historical lender policy affect the interpretation.</p>'
appendix+='<h3>Research design</h3><p>The sample was explored before the final experiments. The tests use fixed hyperparameters, three random splits for robustness and 1,200 paired bootstrap draws for each scenario payoff difference. The ablation intervals use 1,000 draws. All preprocessing and tree fits use training data. Calibration and threshold selection use disjoint validation subsets in the final policy experiment. Home Credit contains no absolute origination date suitable for a time split. The public LendingClub sample supplies a separate, small vintage comparison.</p>'
(dest/'report.html').write_text(head+'<style>'+css+'</style><h1>EcoFin research report</h1>'+''.join(parts)+appendix+sources,encoding='utf-8')
slides=[s.replace('</section>',f'<p><a href="#s{max(1,i-1)}">Previous</a> · {i}/10 · <a href="#s{min(10,i+1)}">Next</a></p></section>') for i,s in enumerate(parts,1)]
(dest/'presentation.html').write_text(head+'<style>'+css+'section{display:none}section:target,body:not(:has(section:target)) section:first-of-type{display:block}@media print{section{display:block;break-after:page}}</style><body>'+''.join(slides)+'</body>',encoding='utf-8')
(dest/'summary.md').write_text('# What repayment history adds\n\nOn 44,020 Home Credit applicants without a bureau match, pre-application payment and loan history raised held-out AUC from 0.652 to 0.680 without external scores. Under simulated 3% and 27% margins and 60% loss, profit regression gained 5,808 units per applicant over a single risk cutoff. Giving the risk model the same contract economics recovered 5,404 units. Much of the apparent advantage came from using contract terms in the decision. A small separate sample of resolved LendingClub loans favored the default policy. The evidence supports modeling risk and comparing policies, while validating individual credit limits requires additional data.\n',encoding='utf-8')
