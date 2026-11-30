# -*- coding: utf-8 -*-
"""nii_nim_engine.py — 净息差 NIM 计算引擎（NII 链路口径）

业务规则
--------
    NIM = 年化 NII ÷ 生息资产项目期初余额总和 × 100%

其中 NII 来自 ``nii_engine.compute_nii``（逐月平均余额法计息）；年化系数
``12 / period_months``。当 NII 已是完整 12 个月时 ``period_months=12``，系数为 1；
若传入的是 24 个月累计 NII，则按 24 个月年化，避免把两年利息当成一年。

配套诊断（对齐同事 ``indicator_engine/nii_nim_engine.py``）：
- 生息资产收益率 = 年化利息收入 / 生息资产期初余额
- 计息负债成本率 = 年化利息支出 / 计息负债期初余额
- 净利息收益率 NIS = 资产收益率 − 负债成本率
- 负债支持率 k = 计息负债期初余额 / 生息资产期初余额
- 恒等式推算 NIM = 资产收益率 − 负债成本率 × k
- 恒等式偏差（百分点）= 主口径 NIM − 推算 NIM
- 参考口径：平均余额 NIM、期末余额 NIM

主要 API
--------
- ``compute_nim_from_result(nii_result, period_months=12, ...)`` 从 NIIResult 派生
- ``format_report(result)``                                   文本报表

依赖同目录下的 nii_engine.py。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

try:
    from .nii_engine import NIIResult, compute_nii
except ImportError:  # 兼容同目录直接运行
    from nii_engine import NIIResult, compute_nii

YI = 1e8  # 亿元 → 元


@dataclass
class NIMResult:
    """NIM 计算结果。金额单位：亿元（``*_yuan`` 属性为元）。"""

    nii: float                         # 净利息收入（亿元，计量期口径）
    earning_assets_opening: float      # 生息资产期初余额总和（亿元，NIM 分母）
    nim_pct: float                     # 年化净息差（%，= 年化 NII / 分母 × 100）
    period_months: int = 12            # NII 覆盖的月数
    annualization_factor: float = 1.0  # 年化系数 = 12 / period_months
    nii_annualized: float = 0.0        # 年化 NII（亿元）
    # ---- 配套诊断（非主口径）----
    earning_assets_average: float = 0.0    # 生息资产月均余额总和
    earning_assets_ending: float = 0.0     # 生息资产期末余额总和
    nim_on_average_pct: float = 0.0        # 月均余额口径 NIM（对照值）
    nim_on_ending_pct: float = 0.0         # 期末余额口径 NIM（对照值）
    interest_income_total: float = 0.0     # 计量期利息收入（亿元）
    interest_expense_total: float = 0.0    # 计量期利息支出（亿元）
    liability_opening: float = 0.0          # 计息负债期初余额总和（亿元）
    earning_asset_yield_pct: Optional[float] = None
    liability_cost_pct: Optional[float] = None
    net_interest_spread_pct: Optional[float] = None
    liability_support_ratio: Optional[float] = None
    implied_nim_pct: Optional[float] = None
    identity_gap_pp: Optional[float] = None
    asset_count: int = 0
    opening_balances: List[float] = field(default_factory=list)  # 逐项期初余额
    item_names: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    # ---------- 便捷属性 ----------
    @property
    def nii_yuan(self) -> float:
        return self.nii * YI

    @property
    def earning_assets_opening_yuan(self) -> float:
        return self.earning_assets_opening * YI

    @property
    def nim_ratio(self) -> float:
        """净息差比率（0.0234 = 2.34%）。"""
        return self.nim_pct / 100.0

    @property
    def nim_percent(self) -> float:
        """净息差百分比（2.34，单位 %）。"""
        return self.nim_pct

    @property
    def nim_decimal(self) -> float:
        """兼容旧字段：净息差小数形式。"""
        return self.nim_ratio

    def check_identity(self, tolerance_pp: float = 1e-6) -> Optional[bool]:
        """恒等式校验：主口径 NIM 与推算 NIM 的偏差是否在容差内（百分点）。"""
        if self.identity_gap_pp is None:
            return None
        return abs(self.identity_gap_pp) <= tolerance_pp

    def to_dict(self, unit: str = "yi") -> dict:
        scale = YI if unit == "yuan" else 1.0
        return {
            "unit": "元" if unit == "yuan" else "亿元",
            "nii": self.nii * scale,
            "nii_annualized": self.nii_annualized * scale,
            "earning_assets_opening": self.earning_assets_opening * scale,
            "period_months": self.period_months,
            "annualization_factor": round(self.annualization_factor, 6),
            "nim_ratio": round(self.nim_ratio, 8),
            "nim_percent": round(self.nim_percent, 6),
            "nim_pct": round(self.nim_pct, 6),
            "nim_decimal": round(self.nim_ratio, 8),
            "nim_on_average_pct": round(self.nim_on_average_pct, 6),
            "nim_on_ending_pct": round(self.nim_on_ending_pct, 6),
            "interest_income_total": self.interest_income_total * scale,
            "interest_expense_total": self.interest_expense_total * scale,
            "liability_opening": self.liability_opening * scale,
            "earning_asset_yield_pct": self.earning_asset_yield_pct,
            "liability_cost_pct": self.liability_cost_pct,
            "net_interest_spread_pct": self.net_interest_spread_pct,
            "liability_support_ratio": self.liability_support_ratio,
            "implied_nim_pct": self.implied_nim_pct,
            "identity_gap_pp": self.identity_gap_pp,
            "identity_ok": self.check_identity(),
            "asset_count": self.asset_count,
            "warnings": list(self.warnings),
        }


def _opening_sum(items: Sequence) -> float:
    """提取项目序列/字典序列的期初余额总和。"""
    total = 0.0
    for it in items:
        if isinstance(it, dict):
            v = it.get("期初余额", it.get("opening_balance", 0.0))
        else:
            v = getattr(it, "opening_balance", 0.0)
        try:
            f = float(v) if v is not None else 0.0
        except (TypeError, ValueError):
            f = 0.0
        if math.isfinite(f):
            total += f
    return total


def _mean_balance_of(item) -> float:
    """取项目的月均余额：ItemInterest 用 mean_balance；NIIItem 按平均余额法回算。"""
    mb = getattr(item, "mean_balance", None)
    if mb is not None:
        return float(mb)
    prev = float(item.opening_balance)
    total = 0.0
    for m in getattr(item, "month_end_balances", []) or []:
        cur = float(m)
        total += (prev + cur) / 2.0
        prev = cur
    return total / len(item.month_end_balances) if getattr(item, "month_end_balances", None) else 0.0


def _ending_balance_of(item) -> float:
    """项目期末余额；无月度序列时退回期初余额。"""
    path = getattr(item, "month_end_balances", None) or []
    if path:
        return float(path[-1])
    return float(getattr(item, "opening_balance", 0.0))


def compute_nim_from_result(
    nii_result: NIIResult,
    *,
    period_months: int = 12,
    nii: Optional[float] = None,
    interest_income: Optional[float] = None,
    interest_expense: Optional[float] = None,
) -> NIMResult:
    """从 ``nii_engine`` 的 NIIResult 派生 NIM（主口径：期初余额总和）。

    Args:
        nii_result: NII 引擎结果（可含 1~24 个月序列）
        period_months: ``nii`` 覆盖的月数，用于年化（12/period_months）
        nii: 覆盖 ``nii_result.nii``；例如只取前 12 个月 NII 时传入年度值
        interest_income/interest_expense: 覆盖计量期利息收支（与 ``nii`` 同口径）
    """
    if not isinstance(period_months, int) or not (1 <= period_months <= 24):
        raise ValueError(f"period_months 必须为 1~24 的整数，收到 {period_months!r}")

    opening = _opening_sum(nii_result.assets)
    average = sum(_mean_balance_of(it) for it in nii_result.assets)
    ending = sum(_ending_balance_of(it) for it in nii_result.assets)
    liability_opening = _opening_sum(nii_result.liabilities)
    warnings = list(nii_result.warnings)

    nii_eff = float(nii_result.nii if nii is None else nii)
    income_eff = float(nii_result.interest_income_total if interest_income is None else interest_income)
    expense_eff = float(nii_result.interest_expense_total if interest_expense is None else interest_expense)
    factor = 12.0 / float(period_months)
    nii_annualized = nii_eff * factor

    if opening <= 0:
        warnings.append("生息资产期初余额总和为 0，NIM 无法计算，已置 0")
        nim_pct = 0.0
    else:
        nim_pct = nii_annualized / opening * 100.0

    result = NIMResult(
        nii=nii_eff,
        earning_assets_opening=opening,
        nim_pct=nim_pct,
        period_months=period_months,
        annualization_factor=factor,
        nii_annualized=nii_annualized,
        earning_assets_average=average,
        earning_assets_ending=ending,
        nim_on_average_pct=(nii_annualized / average * 100.0) if average > 0 else 0.0,
        nim_on_ending_pct=(nii_annualized / ending * 100.0) if ending > 0 else 0.0,
        interest_income_total=income_eff,
        interest_expense_total=expense_eff,
        liability_opening=liability_opening,
        asset_count=len(nii_result.assets),
        opening_balances=[it.opening_balance for it in nii_result.assets],
        item_names=[it.name for it in nii_result.assets],
        warnings=warnings,
    )

    # ---- 配套诊断与恒等式（与 NIM 同一期数年化）----
    if opening > 0 and income_eff is not None:
        yield_ratio = income_eff * factor / opening
        result.earning_asset_yield_pct = round(yield_ratio * 100.0, 6)
        if liability_opening > 0:
            cost_ratio = expense_eff * factor / liability_opening
            support = liability_opening / opening
            implied = yield_ratio - cost_ratio * support
            result.liability_cost_pct = round(cost_ratio * 100.0, 6)
            result.net_interest_spread_pct = round((yield_ratio - cost_ratio) * 100.0, 6)
            result.liability_support_ratio = round(support, 8)
            result.implied_nim_pct = round(implied * 100.0, 6)
            result.identity_gap_pp = round((nim_pct / 100.0 - implied) * 100.0, 10)
    return result


def compute_nim(
    earning_assets: Sequence,
    interest_liabilities: Optional[Sequence] = None,
    *,
    nii: Optional[float] = None,
    strict: bool = True,
    rate_unit: str = "percent",
    period_months: int = 12,
) -> NIMResult:
    """计算净息差 NIM = 年化 NII ÷ 生息资产期初余额总和。

    Args:
        earning_assets: 生息资产项目列表
        interest_liabilities: 计息负债项目列表（``nii`` 未给出时必填）
        nii: 直接给定净利息收入（亿元）；给出则跳过 NII 计算
        strict: 透传 ``nii_engine.compute_nii`` 的 14/7 数量硬校验开关
        rate_unit: 透传利率口径（``"percent"`` / ``"decimal"``）
        period_months: ``nii`` 覆盖月数，用于年化
    """
    if nii is None:
        if interest_liabilities is None:
            raise ValueError("未给定 nii 时必须提供 interest_liabilities 以计算 NII")
        nii_result = compute_nii(
            earning_assets, interest_liabilities, strict=strict, rate_unit=rate_unit
        )
    else:
        from .nii_engine import parse_items

        parsed, _ = parse_items(list(earning_assets)) if earning_assets else ([], [])
        nii_result = NIIResult(
            interest_income_total=0.0,
            interest_expense_total=0.0,
            nii=float(nii),
            assets=parsed,
        )
        if not math.isfinite(nii_result.nii):
            raise ValueError(f"nii 必须为有限数值，收到 {nii!r}")
    return compute_nim_from_result(nii_result, period_months=period_months)


def format_report(result: NIMResult) -> str:
    """NIM 计算文本报表。"""
    lines = [
        "=" * 80,
        "净息差（NIM）计算报告 — 口径：年化 NII ÷ 生息资产期初余额总和",
        "=" * 80,
        f"  生息资产项目数        : {result.asset_count}",
        f"  生息资产期初余额总和  : {result.earning_assets_opening:>16,.2f} 亿元"
        f"（{result.earning_assets_opening_yuan:,.2f} 元）",
        f"  净利息收入 NII        : {result.nii:>16,.4f} 亿元"
        f"（计量期 {result.period_months} 个月，年化系数 {result.annualization_factor:.4f}）",
        f"  年化 NII              : {result.nii_annualized:>16,.4f} 亿元",
        "-" * 80,
        f"  净息差 NIM            : {result.nim_pct:.4f} %（比率 {result.nim_ratio:.6f}）",
    ]
    if result.earning_asset_yield_pct is not None:
        lines.append(f"  生息资产收益率        : {result.earning_asset_yield_pct:.4f} %")
    if result.liability_cost_pct is not None:
        lines.append(f"  计息负债成本率        : {result.liability_cost_pct:.4f} %")
    if result.net_interest_spread_pct is not None:
        lines.append(f"  净利息收益率 NIS      : {result.net_interest_spread_pct:.4f} %")
    if result.liability_support_ratio is not None:
        lines.append(f"  负债支持率 k          : {result.liability_support_ratio:.4f}")
    if result.implied_nim_pct is not None:
        lines.append(
            f"  推算 NIM（恒等式）    : {result.implied_nim_pct:.4f} %"
            f"（偏差 {result.identity_gap_pp:.6f} pp，"
            f"{'通过' if result.check_identity() else '不通过'}）"
        )
    if result.earning_assets_average:
        lines.append(
            f"  [对照] 月均余额口径   : {result.nim_on_average_pct:.4f} %"
        )
    if result.earning_assets_ending:
        lines.append(
            f"  [对照] 期末余额口径   : {result.nim_on_ending_pct:.4f} %"
        )
    if result.opening_balances:
        lines.append("  期初余额 Top5:")
        ranked = sorted(
            zip(result.item_names, result.opening_balances), key=lambda x: -x[1]
        )[:5]
        for name, bal in ranked:
            share = bal / result.earning_assets_opening * 100 if result.earning_assets_opening else 0.0
            lines.append(f"    {name:<24}{bal:>14,.2f} 亿元  占比 {share:5.2f}%")
    if result.warnings:
        lines.append(f"  告警: {result.warnings}")
    lines.append("=" * 80)
    return "\n".join(lines)


