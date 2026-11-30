# -*- coding: utf-8 -*-
"""duration_engine.py — 本金重定价久期（65 桶，独立展示模块）

口径（用户已定 A 方案）：
- 输入为张涛引擎期末 ``remaining_principal_360``（35 个账户 × 360 个月本金余额）；
- 按 ``decision_buckets.py`` 的 65 桶聚合（1M..60M + 10Y/15Y/20Y/25Y/30Y）；
- 桶内用本金加权的平均剩余月份作为该桶期限点，避免长桶统一按端点高估久期；
- 折现因子与 EVE 保持一致：年复利 ``1/(1+r)^t``，``t = 月数 / 12``，利率取 T0 国债曲线；
- 资产/负债分别按账户侧别汇总，输出资产久期、负债久期、久期缺口。

该模块只做展示，不进入 LCR/NSFR/CAR/ROE 四指标评分，也不作为优化约束。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

# 与 src/bmd_runtime/colleague/prcp_alm/decision_buckets.py 保持一致的 65 桶；启动时由 common_bmd.service 断言校验
BUCKET_RANGES: Tuple[Tuple[int, int], ...] = (
    tuple((m - 1, m) for m in range(1, 61))
    + ((60, 120), (120, 180), (180, 240), (240, 300), (300, 360))
)


def _as_360(value) -> Optional[List[float]]:
    """把引擎的 [1,360] / [360] / list 统一成 360 个 float。"""
    if value is None:
        return None
    try:
        if hasattr(value, "detach"):
            value = value.detach().cpu()
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
            value = value[0]
        if not isinstance(value, (list, tuple)):
            return None
        out = [float(v) for v in value]
        return out if len(out) == 360 else None
    except Exception:
        return None


def _rate_at_month(rate_pct: Sequence[float], month: float) -> float:
    """T0 曲线按月份线性插值，返回年化小数利率。"""
    if not rate_pct:
        return 0.0
    m = max(1.0, min(360.0, float(month)))
    lo = int(m)
    hi = min(360, lo + 1)
    w = m - lo
    r_lo = float(rate_pct[lo - 1])
    r_hi = float(rate_pct[hi - 1])
    return (r_lo * (1.0 - w) + r_hi * w) / 100.0


def _bucket_time_and_principal(series: Sequence[float]) -> List[Tuple[float, float]]:
    """把 360 月本金聚成 65 桶，返回 [(桶内本金加权平均月, 桶本金), ...]。"""
    out: List[Tuple[float, float]] = []
    for start, end in BUCKET_RANGES:
        vals = [float(v) for v in series[start:end]]
        total = sum(vals)
        if total <= 0:
            out.append((0.0, 0.0))
            continue
        # 下标 start+i 对应第 start+i+1 个月
        weighted_month = sum((start + i + 1) * v for i, v in enumerate(vals)) / total
        out.append((weighted_month, total))
    return out


def _side_of_account(code: str, side_by_code: Dict[str, str]) -> str:
    side = str(side_by_code.get(code, "")).upper()
    if side.startswith("A"):
        return "A"
    if side.startswith("L"):
        return "L"
    return ""


def compute_principal_duration(
    remaining_principal_360: Optional[Dict[str, object]],
    account_codes: Optional[Sequence[str]],
    account_sides: Optional[Sequence[str]],
    curve_rates_pct: Optional[Sequence[float]],
) -> Dict[str, object]:
    """计算本金重定价久期（65 桶）。

    Args:
        remaining_principal_360: {account_code: [360 月本金]}，单位可为百万/元（久期与单位无关）
        account_codes: 引擎账户代码顺序
        account_sides: 与 account_codes 对应的 A/L/E 侧别
        curve_rates_pct: 360 个期限点的年化利率（百分数）

    Returns:
        {
          duration_asset, duration_liability, duration_gap,   # 年
          duration_asset_pv_yi, duration_liability_pv_yi,     # 亿元（本金折现值）
          duration_asset_accounts, duration_liability_accounts,
          duration_bucket_count, duration_method
        }
        无法计算时对应值为 None。
    """
    if not remaining_principal_360:
        return {
            "duration_asset": None,
            "duration_liability": None,
            "duration_gap": None,
            "duration_asset_pv_yi": None,
            "duration_liability_pv_yi": None,
            "duration_asset_accounts": 0,
            "duration_liability_accounts": 0,
            "duration_bucket_count": len(BUCKET_RANGES),
            "duration_method": "principal_repricing_65b",
        }

    codes = list(account_codes or [])
    sides = list(account_sides or [])
    side_by_code = dict(zip(codes, sides))

    agg = {
        "A": {"pv": 0.0, "pv_t": 0.0, "accounts": 0},
        "L": {"pv": 0.0, "pv_t": 0.0, "accounts": 0},
    }

    for code, raw in remaining_principal_360.items():
        series = _as_360(raw)
        if series is None:
            continue
        side = _side_of_account(str(code), side_by_code)
        if side not in agg:
            continue
        buckets = _bucket_time_and_principal(series)
        account_pv = 0.0
        account_pv_t = 0.0
        for month, principal in buckets:
            if principal <= 0 or month <= 0:
                continue
            t = month / 12.0
            df = 1.0 / ((1.0 + _rate_at_month(curve_rates_pct or [], month)) ** t)
            pv = principal * df
            account_pv += pv
            account_pv_t += pv * t
        if account_pv <= 0:
            continue
        agg[side]["pv"] += account_pv
        agg[side]["pv_t"] += account_pv_t
        agg[side]["accounts"] += 1

    def _duration(side: str) -> Optional[float]:
        pv = agg[side]["pv"]
        if pv <= 0:
            return None
        return round(agg[side]["pv_t"] / pv, 6)

    dur_a = _duration("A")
    dur_l = _duration("L")
    gap = round(dur_a - dur_l, 6) if (dur_a is not None and dur_l is not None) else None

    # 引擎本金单位为元；折现值换算成亿元用于诊断（1 亿元 = 1e8 元）
    def _pv_yi(side: str) -> Optional[float]:
        pv = agg[side]["pv"]
        return round(pv / 1e8, 2) if pv > 0 else None

    return {
        "duration_asset": dur_a,
        "duration_liability": dur_l,
        "duration_gap": gap,
        "duration_asset_pv_yi": _pv_yi("A"),
        "duration_liability_pv_yi": _pv_yi("L"),
        "duration_asset_accounts": agg["A"]["accounts"],
        "duration_liability_accounts": agg["L"]["accounts"],
        "duration_bucket_count": len(BUCKET_RANGES),
        "duration_method": "principal_repricing_65b",
    }
