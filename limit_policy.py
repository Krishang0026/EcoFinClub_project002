"""Illustrative decision scenarios, not an operational lending decision."""
def illustrative_limit(monthly_income, estimated_monthly_obligations, default_probability,
                       monthly_payment_per_unit=0.1, cap=100000):
    """Return a hypothetical limit in the same currency as income, or None for review.

    Assumes at most 20% of income for all debt payments and a fixed repayment factor.
    The risk tiers and cap are assumptions, not fitted or validated values.
    """
    from math import isfinite
    if not all(isfinite(value) for value in (monthly_income,estimated_monthly_obligations,default_probability,monthly_payment_per_unit,cap)):
        return None
    if monthly_income <= 0 or estimated_monthly_obligations < 0 or not 0 <= default_probability <= 1 or monthly_payment_per_unit <= 0 or cap <= 0:
        return None
    if default_probability >= .20:
        return None
    affordable = max(0, .20 * monthly_income - estimated_monthly_obligations) / monthly_payment_per_unit
    multiplier = 1.0 if default_probability < .10 else .5
    return min(cap, affordable * multiplier)
