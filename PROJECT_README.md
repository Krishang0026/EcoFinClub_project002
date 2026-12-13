# Credit without bureau history

On 44,020 Home Credit applicants with no bureau-table match, in-house history improved held-out AUC from 0.652 to 0.680. The project compares default and profit targets and adds a credit-limit scenario calculator. Open [the report](report/report.html), [the ten-slide presentation](report/presentation.html), or [the short project summary](report/summary.md). Each HTML file opens directly in a browser. The presentation has Previous and Next controls.

## Reproduce the analysis

Use Python 3.14 and install the direct dependency versions with `python -m pip install -r requirements.txt`. From this directory run `python run_project.py`. The runner audits the raw data, fits the baselines, builds pre-application features, fits the final models, evaluates them, regenerates the report, and checks the outputs. It uses the local input files listed in [DATA.md](DATA.md). Baseline reproduction and bootstrap analyses take several minutes. Model bundles and intermediate tables use local pickle files and should be loaded only from a trusted run.

## Run a fictional case

Run `python score_scenario.py example_scenario.json` after training. The example supplies annual income in dataset currency units and monthly obligations in the same currency. The calculator combines predicted repayment difficulty with assumed affordability and risk tiers. `null` means manual review. See [the example](example_scenario.json) and [the scenario table](results/limit_scenarios.csv). Counterfactual repayment at other limits is unobserved.

## Where the evidence lives

- [Feature ablations](results/ablations.json) isolate the predictive contribution of internal and external data using the original 250-tree comparison. [Sensitivity results](results/final_robustness.csv) use the final 160-tree configuration on three stratified splits and three installment definitions.
- [Profit scenarios](results/final_profit.csv) compare five decision rules in nine hypothetical economic settings. Intervals apply to paired test-borrower differences against the risk-only cutoff. [LendingClub results](results/lendingclub.csv) use observed payments from a separate sample.
- [Calibration](results/final_calibration.csv), [subgroup diagnostics](results/final_groups.csv), [group policy sensitivity](results/group_policy_sensitivity.csv), and [model explanations](results/tree_shap.csv) use the final Home Credit model without external scores. The older subgroups.csv refers to the external-score ablation.
- [Research methods and scope](DATA.md) records feature timing, selection, validation and the changes from the proposed protocol.

This is exploratory research inspired by [Chioda et al.](https://www.nber.org/papers/w33208). Statistical intervals condition on fitted models and selected thresholds. The observations support conclusions about the included historical loans and explicit payoff assumptions.
