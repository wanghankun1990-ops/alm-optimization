"""Workbook-aligned 0..500 KPI scoring and mapped-score penalties."""
from collections.abc import Mapping
from pathlib import Path
import math

import torch

from ._cache import read_json

THIRD_PARTY_REFERENCE_PATH = Path(__file__).parent / 'third_party_score_reference.json'


def load_reference():
    """Load the vendored third-party seven-indicator segment configuration."""
    return read_json(THIRD_PARTY_REFERENCE_PATH)


def load_weights(config=None):
    """Load four equally weighted rule shares."""
    if config is None:
        config = read_json(Path(__file__).parent / 'rule_score_weights.json')
    elif isinstance(config, (str, Path)):
        config = read_json(config)
    codes = {'LCR', 'NSFR', 'EVE', 'CAR'}
    if not isinstance(config, Mapping) or set(config) != codes:
        raise ValueError('Weights must specify exactly LCR, NSFR, EVE and CAR')
    if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
           for value in config.values()):
        raise ValueError('Each workbook rule weight must be positive and finite')
    if not math.isclose(math.fsum(config.values()), 1., rel_tol=0., abs_tol=1e-9):
        raise ValueError('The four rule weights must sum to one')
    return {code: float(config[code]) for code in sorted(codes)}


def score_indicator(code, value, reference=None):
    """Interpolate third-party score bands for one raw KPI."""
    data = load_reference() if reference is None else reference
    _validate_code(code, data)
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError('Indicator value must be finite numeric')
    if code == 'EVE' and value < 0:
        raise ValueError('Absolute DeltaEVE ratio must be nonnegative')
    score = _piecewise_score(float(value), _segments(code, data),
                             higher_is_better=data['rules'][code]['higher_is_better'])
    return {'kpi': code, 'value': float(value), 'score': float(score)}


def weighted_score(values, reference=None, *, weights=None):
    """Return the configured weighted score for the four active rule KPIs."""
    data = load_reference() if reference is None else reference
    weights = load_weights(weights)
    if set(values) != set(weights):
        raise ValueError('Exactly the four rule KPI values are required')
    details = {code: score_indicator(code, values[code], data) for code in weights}
    return {'score': math.fsum(weights[code] * details[code]['score'] for code in details),
            'details': details}


def score_delta_eve(value, reference=None):
    """Score absolute DeltaEVE with the configured workbook bands."""
    return score_indicator('EVE', value, reference)


def score_indicator_tensor(code, value, reference=None):
    """Differentiable tensor mapping that follows the third-party segment scan."""
    if not isinstance(value, torch.Tensor) or not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError('Indicator values must be finite floating tensors')
    data=load_reference() if reference is None else reference
    _validate_code(code,data)
    if code=='EVE' and (value<0).any():
        raise ValueError('Absolute DeltaEVE ratio must be nonnegative')
    rows=_segments(code,data)
    nonflat=[r for r in rows if r['upper']>r['lower'] and r['upper_score']!=r['lower_score']]
    if not nonflat:
        raise ValueError(f'{code} requires at least one non-flat scoring band')
    higher=bool(data['rules'][code]['higher_is_better'])
    mapped=torch.zeros_like(value)
    slope_map=torch.zeros_like(value)
    assigned=torch.zeros_like(value,dtype=torch.bool)
    if higher:
        below=value.lt(rows[0]['lower']); above=value.gt(rows[-1]['upper'])
    else:
        below=value.lt(rows[-1]['lower']); above=value.gt(rows[0]['upper'])
    # Third-party out-of-range values score zero, including their boundary-adjacent tails.
    mapped=torch.where(below|above,torch.zeros_like(mapped),mapped)
    assigned=below|above
    for row in rows:
        lo,hi=row['lower'],row['upper']
        if hi<=lo: continue
        mask=value.ge(lo)&value.le(hi)&~assigned
        slope=(row['upper_score']-row['lower_score'])/(hi-lo)
        interp=row['lower_score']+(value.clamp(min=lo,max=hi)-lo)*slope
        grad=slope if slope!=0 else _nearest_nonflat_slope(row,nonflat)
        mapped=torch.where(mask,interp,mapped)
        slope_map=torch.where(mask,value.new_full((),grad),slope_map)
        assigned=assigned|mask
    # Unmatched in-range values follow the third-party scorer's no-match score of zero.
    bounded=mapped.clamp(0.0,500.0)
    return bounded.detach()+(value-value.detach())*slope_map


def score_penalty_tensor(score):
    """Quadratic penalty on the mapped score's distance from 500."""
    if (not isinstance(score, torch.Tensor) or not score.is_floating_point()
            or not torch.isfinite(score).all()):
        raise ValueError('Mapped scores must be finite floating tensors')
    if ((score < 0) | (score > 500)).any():
        raise ValueError('Mapped scores must be between 0 and 500')
    return ((500.0 - score) / 500.0).square()


def weighted_score_tensor(values, reference=None, *, weights=None):
    """Return per-scenario 0..500 weighted score and four component scores."""
    data = load_reference() if reference is None else reference
    weights = load_weights(weights)
    if not isinstance(values, Mapping) or set(values) != set(weights):
        raise ValueError('Exactly the four rule KPI values are required')
    reference_tensor = next(iter(values.values()))
    if not isinstance(reference_tensor, torch.Tensor) or reference_tensor.ndim != 1:
        raise ValueError('KPI tensors must be one-dimensional scenarios')
    for code, value in values.items():
        if (not isinstance(value, torch.Tensor) or value.shape != reference_tensor.shape
                or value.dtype != reference_tensor.dtype or value.device != reference_tensor.device):
            raise ValueError(f'{code} KPI tensor shape, dtype or device mismatch')
    details = {code: score_indicator_tensor(code, values[code], data) for code in weights}
    total = sum(weights[code] * details[code] for code in details)
    return {'score': total, 'details': details}


def score_delta_eve_tensor(value):
    return score_indicator_tensor('EVE', value)


def map_indicator_tensors(values, reference=None):
    """Map exactly the four active raw rule indicators through vendored bands."""
    codes = {'LCR', 'NSFR', 'EVE', 'CAR'}
    if not isinstance(values, Mapping) or set(values) != codes:
        raise ValueError('Exactly LCR, NSFR, EVE and CAR raw indicators are required')
    data = load_reference() if reference is None else reference
    return {code: score_indicator_tensor(code, values[code], data) for code in sorted(codes)}


def _validate_code(code, reference):
    if code not in reference.get('segments', {}):
        raise KeyError(code)


def _segments(code, reference):
    result = []
    for row in reference['segments'][code]:
        lower, upper = float(row['min_value']), float(row['max_value'])
        lower_score = float(row['min_score'])
        upper_score = float(row['max_score'])
        values = (lower, upper, lower_score, upper_score)
        if (not all(math.isfinite(item) for item in values) or upper < lower
                or min(lower_score, upper_score) < 0 or max(lower_score, upper_score) > 500):
            raise ValueError(f'{code} contains an invalid third-party score band')
        result.append({'order':int(row['order']),'lower': lower, 'upper': upper,
                       'lower_score': lower_score, 'upper_score': upper_score})
    result.sort(key=lambda row: row['order'])
    if not result:
        raise ValueError(f'{code} has no workbook score bands')
    return result


def _piecewise_score(value, rows, *, higher_is_better):
    # Third-party implementation scans in seg_order and applies direction-specific boundaries.
    if higher_is_better:
        if value < rows[0]['lower'] or value > rows[-1]['upper']:
            return 0.0
    elif value > rows[0]['upper'] or value < rows[-1]['lower']:
        return 0.0
    for row in rows:
        if row['upper'] > row['lower'] and row['lower'] <= value <= row['upper']:
            fraction = (value - row['lower']) / (row['upper'] - row['lower'])
            return row['lower_score'] + fraction * (row['upper_score'] - row['lower_score'])
    return 0.0


def _nearest_nonflat_slope(row, nonflat):
    midpoint = (row['lower'] + row['upper']) / 2.0
    nearest = min(nonflat, key=lambda item: max(item['lower'] - midpoint, 0.0,
                                                midpoint - item['upper']))
    return ((nearest['upper_score'] - nearest['lower_score']) /
            (nearest['upper'] - nearest['lower']))
