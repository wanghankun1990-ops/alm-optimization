from __future__ import annotations

"""Standalone discount calculation for dated cashflows and a CNY zero curve.

Inputs are cashflow payment months, never original or remaining account tenors.
Amounts stay in the caller's unit. Rates are annual decimals, not percentages.
"""
from collections.abc import Sequence
import math


def _finite(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite numeric')
    return float(value)


def _curve(points: Sequence[tuple[int, float]]):
    if not points:
        raise ValueError('At least one zero-curve point is required')
    parsed=[]
    for month, rate in points:
        if type(month) is not int or month<=0:
            raise ValueError('Curve tenors must be positive whole months')
        parsed.append((month, _finite(rate, 'Annual zero rate')))
    if any(right[0]<=left[0] for left,right in zip(parsed,parsed[1:])):
        raise ValueError('Curve tenors must be strictly increasing')
    return parsed


def interpolate_zero_rate(month: int, curve: Sequence[tuple[int, float]], *,
                          outside: str = 'error') -> float:
    """Linear interpolation; outside points require explicit flat extension."""
    if type(month) is not int or month<=0:
        raise ValueError('Payment month must be a positive integer')
    points=_curve(curve)
    if outside not in ('error','flat'):
        raise ValueError('outside must be error or flat')
    if month<points[0][0]:
        if outside=='flat':return points[0][1]
        raise ValueError('Payment month precedes first curve point')
    if month>points[-1][0]:
        if outside=='flat':return points[-1][1]
        raise ValueError('Payment month exceeds last curve point')
    for (m0,r0),(m1,r1) in zip(points,points[1:]):
        if m0<=month<=m1:
            return r0+(r1-r0)*(month-m0)/(m1-m0)
    return points[0][1]


def discount_factor(month: int, annual_rate: float, *, compounding: str) -> float:
    """Annual compounding matches the attachment; continuous matches the ledger."""
    if type(month) is not int or month<0:
        raise ValueError('Payment month must be a nonnegative integer')
    rate=_finite(annual_rate, 'Annual rate')
    if compounding=='annual':
        if rate<=-1:
            raise ValueError('Annual compounding requires rate above -100%')
        return (1+rate)**(-month/12)
    if compounding=='continuous':
        return math.exp(-rate*month/12)
    raise ValueError('compounding must be annual or continuous')


def discount_cashflows(cashflows: Sequence[tuple[int,float]],
                       curve: Sequence[tuple[int,float]], *,
                       compounding: str, outside: str='error') -> dict:
    """Return an auditable PV for cashflows with explicit payment months."""
    points=_curve(curve)
    rows=[]
    for month, amount in cashflows:
        amount=_finite(amount, 'Cashflow amount')
        if type(month) is not int or month<0:
            raise ValueError('Payment month must be a nonnegative integer')
        rate=points[0][1] if month==0 else interpolate_zero_rate(month,points,outside=outside)
        factor=discount_factor(month,rate,compounding=compounding)
        rows.append({'payment_month':month,'amount':amount,'annual_rate':rate,
                     'discount_factor':factor,'present_value':amount*factor})
    return {'rows':rows,'total_present_value':math.fsum(row['present_value'] for row in rows),
            'compounding':compounding}
