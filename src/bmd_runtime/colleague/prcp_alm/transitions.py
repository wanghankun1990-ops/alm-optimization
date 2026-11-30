"""Fixed T0 issuance terms and consolidated monthly cost."""
import torch
from .decision_buckets import DECISION_BUCKETS

def t0_issuance_terms(book):
    """New lending terms and shares from this row's T0 original-tenor balance."""
    book.validate(initial=False)
    shares=book.original_tenor_weights_65
    if book.spec.zero_t0_account:
        if (shares.abs()>1e-6).any():
            raise ValueError('Zero-T0 account cannot have original issuance weights')
        return (),()
    if (shares.sum(-1)<=0).any():
        raise ValueError('Positive T0 original principal required for rollover')
    if not torch.allclose(shares,shares[:1].expand_as(shares),atol=1e-7,rtol=1e-7):
        raise ValueError('T0 original-tenor shares must agree across scenarios')
    slots=shares[0].nonzero().flatten().tolist()
    weights=shares[0,slots].tolist()
    return tuple(DECISION_BUCKETS[slot] for slot in slots),tuple(weights)


def operating_cost(config, initial_assets, month):
    """Return the configured fixed monthly total in internal million-CNY units."""
    if set(config)!={'monthly_total'}:
        raise ValueError('Operating cost accepts only monthly_total')
    value=config.get('monthly_total')
    if value is None or not torch.isfinite(torch.tensor(float(value))) or float(value)<0:
        raise ValueError('Explicit finite nonnegative operating cost monthly_total required')
    if month<0:
        raise ValueError('Operating-cost month must be nonnegative')
    return float(value)
