"""Shared cash policy configuration for the ledger and rule calculations."""
from pathlib import Path
import json
import math


_CONFIG_PATH = Path(__file__).resolve().parents[2] / 'config_accounts.json'


def load_cash_policy():
    with _CONFIG_PATH.open(encoding='utf-8') as stream:
        policy = json.load(stream)
    enabled = policy.get('cash_topup_enabled', False)
    if not isinstance(enabled, bool):
        raise ValueError('cash_topup_enabled must be a boolean')
    if 'minimum_cash_cny' not in policy:
        raise ValueError('accounts.json must define minimum_cash_cny')
    minimum = policy['minimum_cash_cny']
    if isinstance(minimum, bool) or not isinstance(minimum, (int, float)) or not math.isfinite(minimum) or minimum < 0:
        raise ValueError('minimum_cash_cny must be finite and nonnegative')
    return {'cash_topup_enabled': enabled, 'minimum_cash_cny': float(minimum)}
