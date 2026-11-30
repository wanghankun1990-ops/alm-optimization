"""T0 source inspection and explicit, lossless maturity conversion."""
import math
from decimal import Decimal

SOURCE_65_TENORS = (*range(1, 61), 120, 180, 240, 300, 360)
T0_INTEREST_TENORS = (*range(1, 61), 90, 150, 210, 270, 330)
DEMAND_DEPOSIT_OTHER_WEIGHTS=((1,.46),(3,.03),(12,.12),(36,.12),(60,.27))
DEMAND_DEPOSIT_CODES=frozenset({'S020101010100','S020101020100'})

def allocate_other_to_65(amounts66, account_code):
    """Apply the attachment's explicit 'other' allocation to 65 T0 buckets."""
    if len(amounts66)!=66:
        raise ValueError('Expected 60 monthly, five annual and one other bucket')
    values=list(amounts66[:65]);other=amounts66[65]
    if any(v is None or not math.isfinite(v) or v<0 for v in amounts66):
        raise ValueError('T0 tenor amounts must be finite and nonnegative')
    if account_code in DEMAND_DEPOSIT_CODES:
        for month,weight in DEMAND_DEPOSIT_OTHER_WEIGHTS:
            values[month-1]+=other*weight
    else:
        values[64]+=other
    return values

def t0_interest_plan(balance, principal_65, annual_rate, *, interest_enabled=True):
    """Compute the 65-bucket T0 interest table using each bucket's interval.

    Monthly buckets span one month; each long-year bucket spans its existing
    60-month interval. Interest uses the average balance before and after
    deducting the current bucket principal, multiplied by that interval.
    """
    if len(principal_65)!=len(SOURCE_65_TENORS):
        raise ValueError('T0 principal schedule must contain 65 buckets')
    if any(v is None or not math.isfinite(v) or v<0 for v in principal_65):
        raise ValueError('T0 principal schedule must be finite and nonnegative')
    if not math.isfinite(balance) or balance<0 or not math.isfinite(annual_rate):
        raise ValueError('T0 balance and annual rate must be finite and valid')
    if not interest_enabled:return [0.0]*len(SOURCE_65_TENORS)
    outstanding=balance
    plan=[]
    from .decision_buckets import RANGES
    for principal,(start,end) in zip(principal_65,RANGES):
        closing=max(0.0,outstanding-principal)
        interval_months=end-start
        plan.append((annual_rate/12.0)*interval_months*(outstanding+closing)/2.0)
        outstanding=closing
    return plan

def _source_65_entries(amounts):
    if len(amounts) != len(SOURCE_65_TENORS):
        raise ValueError('Expected 60 monthly and five long-end T0 buckets')
    return [{'tenor_months':month,'amount_CNY':amount}
            for month,amount in zip(SOURCE_65_TENORS,amounts)]

def source_65_original_buckets(amounts, *, grid_months=360):
    """Expand original long-year interval totals into equal monthly terms."""
    return monthly_buckets(_source_65_entries(amounts),grid_months=grid_months,
                           semantics='upper_bound',allocation='uniform')

def source_65_remaining_buckets(amounts, *, grid_months=360):
    """Expand remaining 10Y/15Y/20Y/25Y/30Y interval totals into monthly runoff."""
    return monthly_buckets(_source_65_entries(amounts),grid_months=grid_months,
                           semantics='upper_bound',allocation='uniform')

def source_65_monthly_buckets(amounts, *, grid_months=360):
    """Alias for remaining-term interval expansion."""
    return source_65_remaining_buckets(amounts,grid_months=grid_months)

def monthly_buckets(buckets, *, grid_months=360, semantics=None, allocation=None):
    """Convert amounts already labelled in CNY yuan. Never guess interval allocations."""
    if semantics not in ('point','upper_bound'):
        raise ValueError('Explicit tenor semantics point/upper_bound required')
    if semantics=='upper_bound' and allocation not in ('uniform','end'):
        raise ValueError('Explicit interval allocation uniform/end required')
    result=[Decimal(0)]*grid_months
    previous=0
    for b in sorted(buckets,key=lambda x:x['tenor_months']):
        month=b['tenor_months'];amount=b['amount_CNY']
        if type(month) is not int or not previous<month<=grid_months:
            raise ValueError('Duplicate/out-of-range tenor; truncation forbidden')
        if amount is None or not math.isfinite(amount) or amount<0:
            raise ValueError('Missing/invalid bucket amount')
        value=Decimal(str(amount))
        if semantics=='point' or allocation=='end':result[month-1]+=value
        else:
            share=value/(month-previous)
            for i in range(previous,month-1):result[i]+=share
            result[month-1]+=value-share*(month-previous-1)
        previous=month
    return [float(v) for v in result]
