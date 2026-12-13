# Data and methods

The Home Credit competition supplies application_train.csv.zip, bureau.csv.zip, previous_application.csv.zip and installments_payments.csv.zip. Put these archives directly under data/raw. The study uses the training file with observed TARGET. The competition's separate prediction file has no observed outcomes. Obtain the files under the competition's access terms. [Home Credit data](https://www.kaggle.com/competitions/home-credit-default-risk/data)

For the external comparison, save the linked public sample as data/raw/lendingclub_sample.csv. Its SHA-256 is 6316e220c233052b759d7658de8622e9086ca19cd455ba7940f5dd26cef2bee2. The file contains 803 fully paid and 197 charged-off loans. Sampling weights and the original sampling mechanism are unavailable. [Sample download](https://raw.githubusercontent.com/BrielleCS/LendingClub-Loan-Portfolio-Analysis/main/data/accepted_loans_sample.csv)

## Feature timing and target

Each labeled application has one applicant ID. Absence from the supplied bureau table defines the study cohort. The target is Home Credit's repayment-difficulty flag. Previous application decisions, due dates, and payment dates must strictly precede the current application. A prior application count includes unsuccessful applications. Payment rows require a qualifying previous application. Dates are relative, so calendar-time drift cannot be evaluated reliably in Home Credit.

For each applicant, previous loan, calendar version and installment number, sum payments observed before application and separately sum those made by the scheduled due date. Compare each sum with the maximum prescribed installment amount, allowing 0.01 currency units for rounding. The three behavioral features count included installments and measure the shares underpaid at application and at the due date. The field payment_rows in the model input means installment count after aggregation. Alternative definitions merge versions or take the minimum amount due. Installments with zero observed payment rows have unknown status in this construction. Prior lender behavior differs from non-credit app activity in the source paper.

## Economic experiment

Simulated net payoff on approval equals historical amount times margin for a repayer and minus amount times loss rate for a borrower with repayment difficulty. Rejection pays zero. If margin and loss are known, positive expected payoff requires p < margin/(margin+loss). Contract size scales the payoff. A common cutoff on p can therefore miss opportunities when margins differ. The experiment grants the policy models the stipulated offer terms. With positive margins and losses, classifying payoff sign is mathematically equivalent to classifying repayment.

Classification, direct payoff regression, weighted classification, a calibrated expected-payoff rule, and approve-all are compared on identical applicants. Each scored rule chooses an attainable cutoff on separate validation borrowers, including the option to approve nobody. Weights equal absolute simulated payoff. Reported units are per applicant in the test population, including rejected applicants at zero. Direct gains over a risk-only policy can reflect access to the constructed terms. The analysis does not identify a causal response to margins or limits.

## Validation and differences from the guide

The primary split is random and stratified by target. The final risk model omits opaque external scores and uses native numeric missing-value handling. Earlier baseline and ablation models use different preprocessing and features. Seeds 42, 71 and 109 test sensitivity of risk estimates. The same test split was inspected during development, so the work is exploratory. No prospective preregistration or untouched external Home Credit test cohort exists. Bootstrap intervals resample test applicants conditional on a fitted policy. They omit refitting uncertainty and multiple-comparison adjustment.

Group diagnostics use recorded gender and prior application count. The group-policy sensitivity chooses thresholds on validation data for pooled and separately trained models. Its constraint concerns approval among non-defaulters. Thresholds describe research scenarios. TreeSHAP contributions are measured on the model's log-odds scale using held-out observations. Feature attribution describes model behavior.

The secondary LendingClub check uses resolved loans ordered by issue month, with month boundaries for fitting, threshold selection and evaluation. Cash flow uses total payment less original loan amount and collection recovery fee. Missing funding costs, timing, unobserved rejected loans, sample selection and maturity differences limit comparability. The test uses only 149 loans and historical labels can mature after a later cohort originates. This retrospective split cannot establish live forward performance.

The study uses fixed tree settings, paired bootstrap differences and repeated random splits. It replaces an unavailable Home Credit accounting-profit target with specified scenarios. It evaluates public historical loan outcomes, while credit-limit recommendations remain hypothetical because only the historically granted amount was observed.
