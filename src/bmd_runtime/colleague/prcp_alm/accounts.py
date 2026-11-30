"""Identity-preserving per-account inputs; no automatic financial calibration."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from .decision_buckets import BUCKET_COUNT,DECISION_BUCKETS


def resolve_valuation_basis(configuration=None):
    """Resolve a shared basis from the existing engine account configuration."""
    # Allowed values: current_balance, p_i, discounted_value.
    if configuration is None:
        import json
        from pathlib import Path
        path=Path(__file__).resolve().parents[2]/'config_accounts.json'
        configuration=json.loads(path.read_text(encoding='utf-8'))
    basis=configuration.get('valuation_basis')
    if basis is None:
        configuration=configuration.get('account_configuration',configuration)
        basis=configuration.get('valuation_basis','p_i')
    if basis not in ('current_balance','p_i','discounted_value'):
        raise ValueError('Unsupported valuation_basis: '+str(basis))
    return basis

@dataclass(frozen=True)
class AccountSpec:
    account_id: str
    currency: str
    group: str
    business_growth_rate_annual: float | None
    interest_enabled: bool
    transition_rule: str
    rate_rule: str
    spread_bps_65: tuple[float, ...] | None = None
    grid_months: int = 180
    decision_buckets: tuple[int, ...] = ()
    remaining_kind: str = 'total_cashflows'
    zero_t0_account: bool = False

    def __post_init__(self):
        if self.remaining_kind!='total_cashflows':raise ValueError('Unknown remaining kind')
        if type(self.grid_months) is not int or not 180 <= self.grid_months <= 360:
            raise ValueError('grid_months must be 180..360')
        if not self.account_id or self.currency != 'CNY':
            raise ValueError('Explicit account identity and pre-converted CNY amounts required')
        if self.group not in ('B','K','R','S','O'):
            raise ValueError('Unknown portfolio group')
        if self.group in ('B','K'):
            object.__setattr__(self,'business_growth_rate_annual',None)
        elif self.business_growth_rate_annual is None or not math.isfinite(self.business_growth_rate_annual):
            raise ValueError('Business growth rate must be a finite annual decimal')
        if self.interest_enabled:
            if self.spread_bps_65 is None or len(self.spread_bps_65)!=BUCKET_COUNT or not all(math.isfinite(x) for x in self.spread_bps_65):
                raise ValueError('Interest-bearing account requires 65 finite tenor spreads')
        if not self.transition_rule or not self.rate_rule:
            raise ValueError('Explicit transition and rate rules required')
        if self.zero_t0_account and self.group in ('B','K') and self.decision_buckets:
            raise ValueError('Zero-T0 decision accounts cannot have T0-eligible buckets')
        if self.group in ('B','K') and not self.decision_buckets and not self.zero_t0_account:
            raise ValueError('Decision accounts require explicit T0 monthly terms')
        if self.group in ('B','K') and (self.grid_months!=360 or tuple(sorted(self.decision_buckets))!=self.decision_buckets):
            raise ValueError('Decision accounts require ordered T0-eligible buckets and a 360 monthly grid')
        if self.decision_buckets:
            if self.group not in ('B','K') or len(set(self.decision_buckets))!=len(self.decision_buckets):
                raise ValueError('Decision maturities require unique B/K terms')
            if any(type(m) is not int or not 1<=m<=self.grid_months for m in self.decision_buckets):
                raise ValueError('Decision maturity outside account grid')

@dataclass
class AccountBook:
    spec: AccountSpec
    principal: torch.Tensor
    original_tenor_weights_65: torch.Tensor
    cashflows: torch.Tensor
    balance: torch.Tensor
    interest_plan: torch.Tensor | None = None
    t0_split_available: bool = False

    def validate(self, *, initial=True):
        p=self.principal
        if p.ndim != 2 or p.shape[1] != self.spec.grid_months or not p.is_floating_point():
            raise ValueError('Expected floating (batch,grid_months) known new principal')
        for label,value in [('principal',p),('cashflows',self.cashflows)]:
            if value.shape != p.shape or not torch.isfinite(value).all():
                raise ValueError(f'Invalid {label}')
            if value.device != p.device or value.dtype != p.dtype:
                raise ValueError('Account tensors must share dtype and device')
        weights=self.original_tenor_weights_65
        if weights.shape!=(p.shape[0],BUCKET_COUNT) or not torch.isfinite(weights).all():
            raise ValueError('Invalid fixed 65-bucket original tenor proportions')
        if weights.device!=p.device or weights.dtype!=p.dtype or (weights<0).any():
            raise ValueError('Original tenor proportions must be finite, nonnegative, and match account tensors')
        weight_total=weights.sum(-1)
        if self.spec.zero_t0_account:
            if (weight_total.abs()>1e-6).any():
                raise ValueError('Zero-T0 accounts must retain all-zero original tenor weights')
        elif not torch.allclose(weight_total,torch.ones_like(weight_total),atol=1e-6,rtol=1e-6):
            raise ValueError(f'Fixed original tenor proportions must sum to one; account book {self.spec.account_id}')
        if self.balance.shape != p.shape[:1] or not torch.isfinite(self.balance).all():
            raise ValueError('Invalid balance')
        if self.balance.dtype != p.dtype or self.balance.device != p.device:
            raise ValueError('Balance dtype/device mismatch')
        if (p < 0).any() or (self.balance < 0).any():
            raise ValueError('Account amounts are nonnegative; side carries debit/credit')
        expected=self.cashflows.sum(-1)
        if self.t0_split_available:
            if self.interest_plan is None or self.interest_plan.shape!=p.shape or not torch.isfinite(self.interest_plan).all():
                raise ValueError('Identified T0 split requires a finite 360-month interest plan')
            if not torch.allclose(self.cashflows,p+self.interest_plan,atol=1e-5,rtol=1e-5):
                raise ValueError('T0 total cashflows must equal the separate principal and interest plans')
            if not torch.allclose(self.balance,p.sum(-1),atol=1e-5,rtol=1e-5):
                raise ValueError('Identified current balance must equal remaining principal')
        elif not torch.allclose(expected,self.balance,atol=1e-5,rtol=1e-5):
            raise ValueError('Unsplit remaining total cashflows must reconcile to legacy balance')
        return self

def validate_books(books, *, initial=True):
    if not books or len({b.spec.account_id for b in books}) != len(books):
        raise ValueError('Nonempty, unique leaf accounts required')
    for book in books:
        book.validate(initial=initial)
        if book.principal.shape != books[0].principal.shape:
            raise ValueError('All books must share batch dimensions')
        if book.principal.dtype != books[0].principal.dtype or book.principal.device != books[0].principal.device:
            raise ValueError('All books must share dtype/device')
    return books
