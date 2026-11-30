"""Differentiable periodic ROE calculations for account equity paths."""
import torch


def calculate_periodic_roe_details(equity_path, dividend_path, horizon_months,
                                   add_dividends=True):
    """Calculate 12-month ROE and components without breaking tensor gradients."""
    if not isinstance(equity_path, torch.Tensor) or equity_path.ndim != 2:
        raise ValueError('equity_path must be a [scenario, month] tensor')
    if (not isinstance(dividend_path, torch.Tensor) or
            dividend_path.shape != equity_path.shape or
            dividend_path.dtype != equity_path.dtype or
            dividend_path.device != equity_path.device):
        raise ValueError('dividend_path must match equity_path shape, dtype and device')
    if type(horizon_months) is not int or horizon_months < 1 or horizon_months % 12:
        raise ValueError('horizon_months must be a positive multiple of 12')
    if equity_path.shape[1] != horizon_months + 1:
        raise ValueError('Equity and dividend paths must cover T0 through the evaluation horizon')
    if type(add_dividends) is not bool:
        raise ValueError('add_dividends must be a boolean')

    start_equity = equity_path[:, 0]
    components = {key: [] for key in (
        'roe', 'period_start_equity', 'period_end_equity_before_dividend',
        'dividend_paid_at_period_end', 'period_end_equity_after_dividend')}
    for month in range(12, horizon_months + 1, 12):
        equity_after_dividend = equity_path[:, month]
        dividend = dividend_path[:, month]
        equity_before_dividend = equity_after_dividend + dividend
        equity_for_return = equity_before_dividend if add_dividends else equity_after_dividend
        components['roe'].append(equity_for_return / start_equity - 1.0)
        components['period_start_equity'].append(start_equity)
        components['period_end_equity_before_dividend'].append(equity_before_dividend)
        components['dividend_paid_at_period_end'].append(dividend)
        components['period_end_equity_after_dividend'].append(equity_after_dividend)
        start_equity = equity_after_dividend
    return {key: torch.stack(values, dim=1) for key, values in components.items()}


def calculate_periodic_roe(equity_path, dividend_path, horizon_months,
                           add_dividends=True):
    """Return ROE for completed 12-month periods."""
    return calculate_periodic_roe_details(
        equity_path, dividend_path, horizon_months, add_dividends)['roe']
