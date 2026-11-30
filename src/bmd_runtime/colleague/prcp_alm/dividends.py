"""Configurable annual dividend calculation, independent of ledger mutation."""
import json
import math
from pathlib import Path

DEFAULTS=dict(enabled=True,payout_ratio=.5,profit_threshold=0.,
              cap_to_available_cash=True,minimum_cash_retained=0.,require_positive_equity=False)

def resolve_dividend_config(config=None):
    if isinstance(config,(str,Path)):config=json.loads(Path(config).read_text(encoding='utf-8'))
    if config is None:config={}
    if not isinstance(config,dict) or set(config)-set(DEFAULTS):raise ValueError('Unknown dividend configuration field')
    result={**DEFAULTS,**config}
    for key in ('enabled','cap_to_available_cash','require_positive_equity'):
        if type(result[key]) is not bool:raise ValueError('Dividend boolean required: '+key)
    for key in ('payout_ratio','profit_threshold','minimum_cash_retained'):
        value=result[key]
        if type(value) not in (int,float) or not math.isfinite(value) or value<0:
            raise ValueError('Nonnegative finite dividend parameter required: '+key)
        result[key]=float(value)
    if result['payout_ratio']>1:raise ValueError('Dividend payout_ratio must be 0..1')
    return result

def calculate_dividend(equity,previous_equity,available_cash,config):
    if not config['enabled']:return equity*0
    amount=(equity-previous_equity-config['profit_threshold']).clamp(min=0)*config['payout_ratio']
    if config['require_positive_equity']:amount=amount*(equity>0).to(amount)
    if config['cap_to_available_cash']:
        amount=amount.minimum((available_cash-config['minimum_cash_retained']).clamp(min=0))
    return amount
