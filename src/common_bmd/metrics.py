# -*- coding: utf-8 -*-
"""BMD 指标补全与统一评分。

- CAR/LCR/NSFR/EVE/ROE 来自 BMD 同事规则；
- NII/NIM 用 indicator_engines/nii_engine、nii_nim_engine 在 BMD 月末余额矩阵上补算；
- 久期用 indicator_engines/duration_engine 在 BMD 期末 65 桶本金上补算；
- 评分只走 ScoringEngine（LCR/NSFR/CAR/ROE），EVE 不参评。
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

_SRC = Path(__file__).resolve().parent.parent
_SRC_STR = str(_SRC)


def _ensure_local_src_on_path() -> None:
    """保证项目 src 在 sys.path 上。

    BMD 的 run_bmd_12m 在导入时执行 ``sys.path[:1] = [colleague]``，会覆盖
    sys.path[0]。如果本模块的延迟导入发生在这之后，``indicator_engines`` /
    ``scoring`` 就会找不到。这里在模块导入及补算入口处各兜一次，
    只把项目 src 放回搜索路径，不改变 BMD 已导入的 prcp_engine。
    """
    if _SRC_STR not in sys.path:
        sys.path.insert(0, _SRC_STR)


_ensure_local_src_on_path()

# 必须在补齐 src 路径之后再导入项目内模块。
from scoring.scoring_engine import ScoringEngine

_PARAMS_PATH = _SRC.parent / "data" / "engine_params_real.json"
_SCORING_ENGINE: Optional[ScoringEngine] = None
_ACCOUNT_PARAMS: Optional[Dict] = None


def _get_scoring_engine() -> ScoringEngine:
    global _SCORING_ENGINE
    if _SCORING_ENGINE is None:
        _SCORING_ENGINE = ScoringEngine()
    return _SCORING_ENGINE


def grade_of(score: float) -> str:
    if score >= 400:
        return "A"
    if score >= 300:
        return "B"
    if score >= 200:
        return "C"
    return "D"


def score_indicators(indicators: Dict) -> Tuple[float, Dict]:
    """四指标统一评分入口，与旧路径保持同样的入参口径。"""
    try:
        kpi_values = {
            "LCR": float(indicators.get("lcr", 0.0) or 0.0),
            "NSFR": float(indicators.get("nsfr", 0.0) or 0.0),
            "CAR": float(indicators.get("car", 0.0) or 0.0),
            "ROE": float(indicators.get("roe", 0.0) or 0.0),
        }
        res = _get_scoring_engine().score_all(kpi_values)
        score_500 = round(float(res["total_score"]), 2)
        detail = {"details": res["details"], "missing": res.get("missing", [])}
        detail["total_score"] = score_500
        return score_500, detail
    except Exception as exc:
        logger.warning("评分失败: %s", exc)
        return 0.0, {}


def load_account_params() -> Dict:
    global _ACCOUNT_PARAMS
    if _ACCOUNT_PARAMS is not None:
        return _ACCOUNT_PARAMS
    try:
        _ACCOUNT_PARAMS = json.loads(_PARAMS_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("engine_params_real.json 读取失败: %s", exc)
        _ACCOUNT_PARAMS = {}
    return _ACCOUNT_PARAMS


def _monthly_nim(monthly_nii: Sequence[float],
                 assets: Sequence, months: int) -> List[Optional[float]]:
    """单月 NII / 单月平均生息资产 × 12，得到月年化 NIM。"""
    out: List[Optional[float]] = []
    for m in range(months):
        denom = 0.0
        for item in assets:
            opening = float(getattr(item, "opening_balance", 0.0) or 0.0)
            ends = list(getattr(item, "month_end_balances", ()) or ())
            end = float(ends[m]) if m < len(ends) else opening
            denom += (opening + end) / 2.0
        out.append(round(float(monthly_nii[m]) / denom * 12.0, 6)
                   if denom > 0 and m < len(monthly_nii) else None)
    return out


def derived_metrics(balance_matrix: List[List[float]],
                    account_codes: Sequence[str],
                    final_balance_sheet: List[Dict],
                    curve_rates_pct: Optional[Sequence[float]],
                    months: int = 12) -> Dict:
    """补 NIM/NII/久期；失败时保持 None，不影响 BMD 四指标。"""
    # BMD 运行时代码可能已经覆盖过 sys.path[0]，补算前再兜一次。
    _ensure_local_src_on_path()
    out = {"nim": None, "nii": None, "nim_detail": None,
           "monthly_nii": [], "monthly_nim": [],
           "duration_asset": None, "duration_liability": None, "duration_gap": None,
           "duration_detail": None}
    try:
        from indicator_engines.nii_engine import build_items_from_balance_matrix, compute_nii
        from indicator_engines.nii_nim_engine import compute_nim_from_result

        if not balance_matrix or len(balance_matrix) != len(account_codes):
            return out
        earned_n = max(1, min(months, len(balance_matrix[0]) - 1))
        assets, liabs = build_items_from_balance_matrix(
            balance_matrix, list(account_codes), params=load_account_params(),
            months=earned_n, amount_unit="yuan",
        )
        nii_res = compute_nii(assets, liabs, months=earned_n,
                              rate_unit="percent", strict=False)
        annual_nii = sum(nii_res.monthly_nii[:earned_n])
        annual_income = sum(nii_res.monthly_income[:earned_n])
        annual_expense = sum(nii_res.monthly_expense[:earned_n])
        nim_res = compute_nim_from_result(
            nii_res, period_months=12, nii=annual_nii,
            interest_income=annual_income, interest_expense=annual_expense,
        )
        out["nii"] = round(float(annual_nii), 4)
        out["nim"] = round(float(nim_res.nim_ratio), 6)
        out["nim_detail"] = nim_res.to_dict(unit="yi")
        out["monthly_nii"] = [round(float(v), 4) for v in nii_res.monthly_nii[:earned_n]]
        out["monthly_nim"] = _monthly_nim(nii_res.monthly_nii, assets, earned_n)
    except Exception as exc:
        logger.warning("NIM/NII 计算失败，保持 None: %s", exc)

    try:
        from indicator_engines.duration_engine import compute_principal_duration
        if not curve_rates_pct:
            return out
        principals = {row["account_code"]: row.get("remaining_principal_360")
                      for row in final_balance_sheet
                      if row.get("remaining_principal_360") is not None}
        codes = [row["account_code"] for row in final_balance_sheet]
        sides = [row.get("side") or ("A" if str(row["account_code"]).startswith("S01") else "L")
                 for row in final_balance_sheet]
        dur = compute_principal_duration(principals, codes, sides, curve_rates_pct)
        out["duration_detail"] = dur
        for key in ("duration_asset", "duration_liability", "duration_gap"):
            if dur.get(key) is not None:
                out[key] = round(float(dur[key]), 4)
    except Exception as exc:
        logger.warning("久期计算失败，保持 None: %s", exc)
    return out


def monthly_roe_cumulative_from_paths(equity_path, dividend_path,
                                      add_dividends: bool = False) -> List[Optional[float]]:
    """严格逐月累计 ROE：M_m = equity_m / equity_T0 - 1。

    add_dividends=false 时 M12 与 BMD 年度 ROE 完全同源；
    该序列就是页面“月度 ROE”的累计口径。
    """
    if equity_path is None:
        return []
    try:
        import torch
        eq = torch.as_tensor(equity_path, dtype=torch.float64)
        dv = torch.as_tensor(dividend_path, dtype=torch.float64) if dividend_path is not None else None
    except Exception:
        return []
    if eq.ndim != 2 or eq.shape[0] == 0 or eq.shape[1] < 13:
        return []
    base = float(eq[:, 0].mean().item())
    if not base:
        return []
    out: List[Optional[float]] = []
    for m in range(1, 13):
        post = float(eq[:, m].mean().item())
        dividend = float(dv[:, m].mean().item()) if dv is not None else 0.0
        numerator = post + dividend if add_dividends else post
        out.append(round(numerator / base - 1.0, 8))
    return out


def monthly_roe_from_paths(equity_path, dividend_path,
                           add_dividends: bool = False) -> List[Optional[float]]:
    """严格逐月单月 ROE：M_m = equity_m / equity_(m-1) - 1。"""
    if equity_path is None or dividend_path is None:
        return []
    try:
        import torch
        eq = torch.as_tensor(equity_path, dtype=torch.float64)
        dv = torch.as_tensor(dividend_path, dtype=torch.float64)
    except Exception:
        return []
    if eq.ndim != 2 or dv.shape != eq.shape or eq.shape[1] < 13:
        return []
    n = min(12, eq.shape[1] - 1)
    out: List[Optional[float]] = []
    for m in range(1, n + 1):
        prev = float(eq[:, m - 1].mean().item())
        post = float(eq[:, m].mean().item())
        dividend = float(dv[:, m].mean().item())
        numerator = post + dividend if add_dividends else post
        out.append(round(numerator / prev - 1.0, 8) if prev else None)
    return out


def build_monthly_metrics(monthly_records: List[Dict],
                          annual_roe: float,
                          monthly_nii: Sequence[float],
                          monthly_nim: Sequence[Optional[float]],
                          monthly_roe: Optional[Sequence[float]] = None,
                          monthly_roe_return: Optional[Sequence[float]] = None,
                          add_dividends: bool = False) -> Dict:
    """从 BMD monthly_records 构造月度序列。

    `roe` 为严格逐月累计口径（T0→M_m），M12 与年度 ROE 同源；
    `roe_monthly` 为严格单月环比口径（M_(m-1)→M_m），供逐月收益分析。
    两者都来自 BMD `equity_valuation_path`，不再按年度 ROE 线性摊派。
    """
    n = len(monthly_records)
    car, lcr, nsfr, eve = [], [], [], []
    for rec in monthly_records:
        raw = rec.get("indicators_raw") or {}
        car.append(float(raw.get("CAR", 0.0) or 0.0))
        lcr.append(float(raw.get("LCR", 0.0) or 0.0))
        nsfr.append(float(raw.get("NSFR", 0.0) or 0.0))
        # BMD 原始 EVE 是小数，页面按百分数展示
        eve.append(float(raw.get("EVE", 0.0) or 0.0) * 100.0)

    if monthly_roe is not None:
        roe = [None if v is None else round(float(v), 8) for v in list(monthly_roe)[:n]]
        roe_monthly = ([None if v is None else round(float(v), 8)
                        for v in list(monthly_roe_return)[:n]]
                       if monthly_roe_return is not None else [])
        basis = ("BMD equity_valuation_path: roe=cumulative T0->M_m, "
                 "roe_monthly=M_(m-1)->M_m; M12 equals BMD annual ROE when add_dividends=false")
    else:
        # 兜底：从月度记录的同源权益路径算，仍逐月，不做年度摊派。
        used_discounted = all(
            rec.get("equity_discounted_CNY") is not None
            and rec.get("equity_discounted_prev_CNY") is not None
            for rec in monthly_records)
        roe, roe_monthly, base = [], [], None
        for idx, rec in enumerate(monthly_records):
            if used_discounted:
                prev = rec.get("equity_discounted_prev_CNY")
                post = rec.get("equity_discounted_CNY")
            else:
                prev = rec.get("equity_prev_CNY")
                post = rec.get("equity_CNY")
            dividend = float(rec.get("dividend_CNY") or 0.0)
            try:
                prev = float(prev)
                post = float(post)
            except (TypeError, ValueError):
                roe.append(None)
                roe_monthly.append(None)
                continue
            if idx == 0:
                base = prev
            numerator = post + dividend if add_dividends else post
            roe.append(round(numerator / base - 1.0, 8)
                       if base else None)
            roe_monthly.append(round(numerator / prev - 1.0, 8) if prev else None)
        basis = ("BMD monthly {} equity path fallback (cumulative/return); add_dividends={}"
                 .format("discounted" if used_discounted else "book", bool(add_dividends)))
    return {
        "car": car,
        "lcr": lcr,
        "nsfr": nsfr,
        "eve": eve,
        "roe": roe,
        "roe_monthly": roe_monthly,
        "nii": [round(float(v), 4) for v in list(monthly_nii)[:n]],
        "nim": [round(float(v), 6) if v is not None else None
                for v in list(monthly_nim)[:n]],
        "monthly_roe_basis": basis,
    }
