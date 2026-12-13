from pathlib import Path
import json
import numpy as np
import pandas as pd
from research import OUT
from final_study import cutoff
from limit_policy import illustrative_limit
from score_scenario import score

assert cutoff([.5,.5,.1],[9,-10,-3])==np.inf
assert cutoff([.8,.5,.5],[2,5,-9])==.8
assert illustrative_limit(30000,3000,.099)==30000
assert illustrative_limit(30000,3000,.10)==15000
assert illustrative_limit(30000,3000,.20) is None
assert illustrative_limit(float('nan'),0,.05) is None
assert illustrative_limit(10000,3000,.05)==0
pred=score(**json.loads(Path('example_scenario.json').read_text()))
assert 0< pred['estimated_repayment_difficulty'] <1
profit=pd.read_csv(OUT/'final_profit.csv')
assert len(profit)==45 and profit.groupby(['spread','loss']).size().eq(5).all()
assert profit.approval.between(0,1).all() and (profit.lower<=profit.upper).all()
assert len(pd.read_csv(OUT/'final_robustness.csv'))==15
assert pd.read_csv(OUT/'lendingclub.csv').iloc[0][['fit','validation','test']].sum()==1000
assert Path('report/presentation.html').read_text(encoding='utf-8').count('<section id=')==10
for name in ['risk.png','profit.png','report.html','summary.md']:
    assert (Path('report')/name).stat().st_size>100
print('Verified threshold ties, limit boundaries, saved model scoring, experiment coverage and deliverables.')
