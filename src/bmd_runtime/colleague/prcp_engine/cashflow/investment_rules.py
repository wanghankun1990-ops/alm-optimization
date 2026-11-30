from __future__ import annotations

"""Investment admission; see the 2026-09-18 investment-admissibility spec.

Cash flows/prices/fees are per unit face. Spread is already in cash flows.
This is a business extension of the paper, not a change to market pricing.
"""
import torch


def investment_eligibility(
    cashflows: torch.Tensor,
    maturities: torch.Tensor,
    execution_price: float | torch.Tensor = 1.0,
    fees: float | torch.Tensor = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return separate nonnegative-coupon and lifetime-net-receipt masks.

    cashflows: (..., contracts, months), maturities: (contracts,) in months.
    Unit principal is returned at maturity. All contractual months are checked.
    """
    if cashflows.ndim < 2 or maturities.ndim != 1:
        raise ValueError("Expected cashflow grids and a maturity vector")
    if (cashflows.shape[-2] != maturities.numel()
            or (maturities < 1).any() or (maturities > cashflows.shape[-1]).any()):
        raise ValueError("Maturities must match contracts and fit the full cashflow grid")
    price = torch.as_tensor(execution_price, device=cashflows.device, dtype=torch.float64)
    cost = torch.as_tensor(fees, device=cashflows.device, dtype=torch.float64)
    if (not torch.isfinite(cashflows).all() or not torch.isfinite(price).all()
            or not torch.isfinite(cost).all() or (price < 0).any() or (cost < 0).any()):
        raise ValueError("Require finite cashflows and nonnegative prices/fees")
    principal = torch.nn.functional.one_hot(
        maturities.to(device=cashflows.device, dtype=torch.long) - 1,
        num_classes=cashflows.shape[-1],
    ).to(torch.float64)
    full = cashflows.double()
    coupon_ok = (full - principal >= 0).all(dim=-1)
    net_ok = full.sum(dim=-1) >= price + cost
    return coupon_ok, net_ok
