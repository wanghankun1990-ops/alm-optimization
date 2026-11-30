"""Adapt a 180-month market curve to a longer account maturity grid."""

import torch


def check_market_tenors(market_paths: torch.Tensor, grid_months: int) -> None:
    if not isinstance(market_paths, torch.Tensor) or market_paths.ndim != 3:
        raise ValueError('Market paths must have scenario, time and tenor axes')
    if type(grid_months) is not int or not 180 <= grid_months <= 360:
        raise ValueError('Account maturity grid must be 180..360 months')
    width = market_paths.shape[-1]
    if width != grid_months and not (width == 180 and grid_months > 180):
        raise ValueError('Market tenor grid must match accounts or contain 180 months')


def extend_market_tenors(market_paths: torch.Tensor, grid_months: int) -> torch.Tensor:
    """Use each scenario/month's 180M yield for every missing longer tenor."""
    check_market_tenors(market_paths, grid_months)
    if market_paths.shape[-1] == grid_months:
        return market_paths
    tail = market_paths[..., 179:180].expand(*market_paths.shape[:-1], grid_months - 180)
    return torch.cat((market_paths, tail), dim=-1)
