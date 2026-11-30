# -*- coding: utf-8 -*-
"""
nii_engine.py — 净利息收入（NII）计算引擎
==========================================

按「月度平均余额法」逐项计算生息资产利息收入与计息负债利息支出，汇总得到
净利息收入（NII = 利息收入合计 − 利息支出合计）。

计算规则（与业务约定一一对应）
------------------------------
**规则 1**：输入为两个列表 —— 生息资产项目列表、计息负债项目列表。

**规则 2**：生息资产列表含 14 个项目，计息负债列表含 7 个项目
（数量校验见 ``EXPECTED_EARNING_ASSET_COUNT`` / ``EXPECTED_INTEREST_LIABILITY_COUNT``，
``strict=True`` 时严格校验，``strict=False`` 仅告警）。

**规则 3**：每个项目字段

=================  ============================================================
字段               说明
=================  ============================================================
名称               项目名称（可选）
期初余额           单位：亿元
加权平均利率       单位：百分比（4.65 表示 4.65%）
月末余额数组       12 个元素，第 1~12 月月末余额，单位：亿元
=================  ============================================================

**规则 4**：月度利息

::

    第 1 个月：  (期初余额 + 第1月月末余额) / 2 × 加权平均利率 / 12
    第 m 个月：  (第 m-1 月月末余额 + 第 m 月月末余额) / 2 × 加权平均利率 / 12
                 （m = 2..12）

**规则 5**：年度利息 = 12 个月月度利息之和。

**规则 6**：利息收入合计 = 生息资产各项目年度利息之和。

**规则 7**：利息支出合计 = 计息负债各项目年度利息之和。

**规则 8**：净利息收入 NII = 利息收入合计 − 利息支出合计。

单位约定
--------
输入余额为**亿元**，利率为**百分比**；输出月度利息、年度利息、NII 一律为**亿元**。
需要与项目其余模块（元口径）对接时，用 ``NIIResult.nii_yuan`` / ``to_dict(unit="yuan")``。

输入格式
--------
每个项目可以是 dict（中英文键均支持）或 :class:`NIIItem`::

    {"name": "对公贷款", "期初余额": 20000, "加权平均利率": 4.65,
     "月末余额": [20100, 20200, ... 共 12 个]}

    # 等价英文键
    {"name": "对公贷款", "opening_balance": 20000, "annual_rate_pct": 4.65,
     "month_end_balances": [20100, 20200, ...]}

用法
----
::

    from indicator_engines.nii_engine import compute_nii, format_report

    result = compute_nii(earning_assets, interest_liabilities)
    result.nii                  # 净利息收入（亿元）
    result.interest_income_total
    result.interest_expense_total
    result.monthly_nii          # 12 个月的 NII 序列
    result.assets[0].monthly_interest   # 逐项 12 个月月度利息
    print(format_report(result))

命令行自检::

    python src/indicator_engines/nii_engine.py
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

__version__ = "1.0.0"

__all__ = [
    "NIIItem",
    "ItemInterest",
    "NIIResult",
    "EXPECTED_EARNING_ASSET_COUNT",
    "EXPECTED_INTEREST_LIABILITY_COUNT",
    "EARNING_ASSET_ACCOUNT_CODES",
    "INTEREST_LIABILITY_ACCOUNT_CODES",
    "DEFAULT_MONTHS",
    "parse_items",
    "compute_nii",
    "build_items_from_balance_matrix",
    "build_pre_items_from_balance_sheet",
    "month_ends_from_maturities",
    "transform_maturity_item",
    "build_items_from_maturity_schedule",
    "format_report",
]

# 规则 2：项目数量约定
EXPECTED_EARNING_ASSET_COUNT = 14
EXPECTED_INTEREST_LIABILITY_COUNT = 7

# 加工前项目账户编码白名单（唯一数据源，供过滤与 Excel 解析共用）
#: 生息资产项目账户编码（顺序即输出列表顺序）
EARNING_ASSET_ACCOUNT_CODES: Tuple[str, ...] = (
    "S01010101000000",  # 1.1 对公一般贷款
    "S01010102000000",  # 1.2 个人贷款
    "S01010103000000",  # 1.3 信用卡贷款
    "S01010104000000",  # 1.4 票据贴现
    "S01010105000000",  # 1.5 非银贷款
    "S010102010100",    # 2.1.1 金市自营债券
    "S010102010200",    # 2.1.2 司库债券
    "S01010202000000",  # 2.2 结构化融资
    "S01010203000000",  # 2.3 同业资产（不含拆放非银）
    "S01010204000000",  # 2.4 存款准备金
    "S01010301000000",  # 3.1 FVTPL类资产
    "S01020100000000",  # 1. 外币贷款
    "S01020201000000",  # 2.1 外币债券
    "S01020202000000",  # 2.2 同业资产（外币）
)

#: 计息负债项目账户编码
INTEREST_LIABILITY_ACCOUNT_CODES: Tuple[str, ...] = (
    "S020101010100",    # 1.1.1 对公活期存款
    "S020101010200",    # 1.1.2 对公定期存款
    "S020101020100",    # 1.2.1 零售活期存款
    "S020101020200",    # 1.2.2 零售定期存款
    "S02010200000000",  # 2. 人民币市场化负债
    "S02020100000000",  # 1. 外币存款
    "S02020200000000",  # 2. 外币市场化负债
)

# 规则 3/4/5：默认 12 个月
DEFAULT_MONTHS = 12

# 亿元
YI = 1.0e8

# 字段别名（中文键优先，兼容英文键与常见变体）
_NAME_KEYS = ("name", "项目名称", "item_name", "account_name", "科目名称")
_CODE_KEYS = ("code", "account_code", "科目编码", "item_code")
_OPENING_KEYS = ("opening_balance", "期初余额", "begin_balance", "balance_start", "期初")
_RATE_KEYS = ("annual_rate_pct", "加权平均利率", "annual_rate", "rate", "rate_pct")
_MONTH_KEYS = ("month_end_balances", "月末余额", "monthly_balances", "month_end", "monthly")


# ============================================================
# 基础工具
# ============================================================
def _as_float(value, default: float = 0.0) -> float:
    """安全转 float：兼容 '-' / 空 / NaN / inf / 千分位字符串。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) else default
    text = str(value).strip().replace(",", "")
    if text in ("", "-", "--", "nan", "NaN", "None", "null"):
        return default
    try:
        v = float(text)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _pick(mapping: Mapping, keys: Sequence[str]):
    """按别名列表取值，返回 (找到的键, 值)；全未命中返回 (None, None)。"""
    for key in keys:
        if key in mapping:
            return key, mapping[key]
    return None, None


# ============================================================
# 输入项目
# ============================================================
@dataclass(frozen=True)
class NIIItem:
    """一个生息资产 / 计息负债项目（规则 3）。

    属性:
        name: 项目名称
        code: 项目编码（可选，便于与科目表对应）
        opening_balance: 期初余额（亿元）
        annual_rate_pct: 加权平均利率（百分比，4.65 = 4.65%）
        month_end_balances: 12 个月月末余额（亿元）
    """

    name: str
    opening_balance: float
    annual_rate_pct: float
    month_end_balances: Tuple[float, ...]
    code: str = ""

    # ---------- 构造 ----------
    @classmethod
    def from_mapping(cls, data: Mapping, months: int = DEFAULT_MONTHS) -> "NIIItem":
        """从 dict 构造，兼容中英文键，并做完整字段校验。"""
        if not isinstance(data, Mapping):
            raise TypeError(f"项目必须是 dict 或 NIIItem，收到 {type(data).__name__}")

        _, name = _pick(data, _NAME_KEYS)
        _, code = _pick(data, _CODE_KEYS)
        open_key, opening = _pick(data, _OPENING_KEYS)
        rate_key, rate = _pick(data, _RATE_KEYS)
        month_key, month_values = _pick(data, _MONTH_KEYS)

        if open_key is None:
            raise ValueError(f"项目缺少「期初余额」字段（可接受键名：{_OPENING_KEYS}），输入={data!r}")
        if rate_key is None:
            raise ValueError(f"项目缺少「加权平均利率」字段（可接受键名：{_RATE_KEYS}），输入={data!r}")
        if month_key is None:
            raise ValueError(f"项目缺少「月末余额」数组字段（可接受键名：{_MONTH_KEYS}），输入={data!r}")

        if isinstance(month_values, (str, bytes)) or not isinstance(month_values, (list, tuple)):
            raise TypeError(f"「月末余额」必须是长度为 {months} 的数组，收到 {type(month_values).__name__}")

        balances = tuple(_as_float(v) for v in month_values)
        if len(balances) != months:
            raise ValueError(
                f"「月末余额」数组长度必须为 {months}（规则 3），"
                f"项目「{name or code or '未命名'}」实际为 {len(balances)}"
            )

        return cls(
            name=str(name) if name else (str(code) if code else "未命名项目"),
            code=str(code) if code else "",
            opening_balance=_as_float(opening),
            annual_rate_pct=_as_float(rate),
            month_end_balances=balances,
        )

    # ---------- 便捷属性 ----------
    def to_input_dict(self, unit: str = "yi") -> dict:
        """回写为标准输入形态（便于日志/落库/前端回显）。"""
        scale = YI if unit == "yuan" else 1.0
        return {
            "name": self.name,
            "code": self.code,
            "opening_balance": self.opening_balance * scale,
            "annual_rate_pct": self.annual_rate_pct,
            "month_end_balances": [b * scale for b in self.month_end_balances],
        }


def parse_items(
    items: Union[Sequence[Mapping], Sequence[NIIItem]],
    *,
    months: int = DEFAULT_MONTHS,
    label: str = "项目",
    expected_count: Optional[int] = None,
    strict: bool = True,
) -> Tuple[List[NIIItem], List[str]]:
    """把原始列表解析为 ``NIIItem`` 列表，并做数量 / 字段校验。

    参数:
        items: dict 或 NIIItem 组成的列表
        months: 月末余额数组长度（默认 12）
        label: 报错时的中文标签（如「生息资产项目」）
        expected_count: 期望项目数；None 表示不校验
        strict: True 时数量不符直接抛错；False 时仅记告警

    返回:
        (items, warnings)
    """
    if items is None:
        items = []
    if isinstance(items, Mapping):
        raise TypeError(f"{label}列表必须为数组，不能是单个对象")

    parsed: List[NIIItem] = []
    for index, raw in enumerate(items):
        try:
            parsed.append(raw if isinstance(raw, NIIItem) else NIIItem.from_mapping(raw, months=months))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}第 {index + 1} 项解析失败：{exc}") from exc

    warnings: List[str] = []
    if expected_count is not None and len(parsed) != expected_count:
        message = f"{label}应为 {expected_count} 个，实际 {len(parsed)} 个"
        if strict:
            raise ValueError(message + "（如需放宽请设 strict=False）")
        warnings.append(message)

    if not parsed:
        warnings.append(f"{label}为空，相关利息合计按 0 处理")
    return parsed, warnings


# ============================================================
# 计算结果
# ============================================================
@dataclass(frozen=True)
class ItemInterest:
    """单个项目的利息计算结果（规则 4/5 的落点）。"""

    name: str
    code: str
    opening_balance: float
    annual_rate_pct: float
    month_end_balances: Tuple[float, ...]
    average_balances: Tuple[float, ...]     # 12 个月的平均余额（亿元）
    monthly_interest: Tuple[float, ...]     # 12 个月的月度利息（亿元）
    annual_interest: float                  # 年度利息（亿元）= 月度利息之和
    kind: str                               # "asset" / "liability"

    @property
    def mean_balance(self) -> float:
        """月均余额（12 个月平均余额的算术平均，亿元）。"""
        return sum(self.average_balances) / len(self.average_balances) if self.average_balances else 0.0

    @property
    def effective_rate_pct(self) -> float:
        """按年度利息 / 月均余额反算的实际年化利率（百分比）。"""
        mean_balance = self.mean_balance
        return (self.annual_interest / mean_balance * 100.0) if mean_balance else 0.0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "code": self.code,
            "kind": self.kind,
            "opening_balance": self.opening_balance,
            "annual_rate_pct": self.annual_rate_pct,
            "month_end_balances": list(self.month_end_balances),
            "average_balances": list(self.average_balances),
            "monthly_interest": list(self.monthly_interest),
            "annual_interest": self.annual_interest,
            "mean_balance": self.mean_balance,
            "effective_rate_pct": self.effective_rate_pct,
        }


@dataclass
class NIIResult:
    """NII 汇总结果（规则 6/7/8）。所有金额单位：亿元。"""

    interest_income_total: float        # 利息收入合计
    interest_expense_total: float       # 利息支出合计
    nii: float                          # 净利息收入 = 收入合计 − 支出合计
    assets: List[ItemInterest] = field(default_factory=list)
    liabilities: List[ItemInterest] = field(default_factory=list)
    months: int = DEFAULT_MONTHS
    warnings: List[str] = field(default_factory=list)

    # ---------- 汇总派生 ----------
    @property
    def nii_yuan(self) -> float:
        """净利息收入（元），便于与项目其余模块（元口径）对接。"""
        return self.nii * YI

    @property
    def interest_income_yuan(self) -> float:
        return self.interest_income_total * YI

    @property
    def interest_expense_yuan(self) -> float:
        return self.interest_expense_total * YI

    @property
    def avg_earning_assets(self) -> float:
        """生息资产月均余额合计（亿元）。"""
        return sum(item.mean_balance for item in self.assets)

    @property
    def avg_interest_liabilities(self) -> float:
        """计息负债月均余额合计（亿元）。"""
        return sum(item.mean_balance for item in self.liabilities)

    @property
    def monthly_income(self) -> List[float]:
        """12 个月利息收入序列（亿元）。"""
        return _sum_by_month(self.assets, self.months)

    @property
    def monthly_expense(self) -> List[float]:
        """12 个月利息支出序列（亿元）。"""
        return _sum_by_month(self.liabilities, self.months)

    @property
    def monthly_nii(self) -> List[float]:
        """12 个月净利息收入序列（亿元）。"""
        return [round(i - e, 10) for i, e in zip(self.monthly_income, self.monthly_expense)]

    @property
    def opening_earning_assets(self) -> float:
        """生息资产期初余额总和（亿元，NIM 主口径分母）。"""
        return sum(item.opening_balance for item in self.assets)

    @property
    def opening_interest_liabilities(self) -> float:
        """计息负债期初余额总和（亿元）。"""
        return sum(item.opening_balance for item in self.liabilities)

    @property
    def implied_nim_pct(self) -> float:
        """反算 NIM（百分比）= NII ÷ 生息资产期初余额总和 × 100。

        口径约定（2026-10-30 确认）：NIM = NII / Σ生息资产期初余额。
        与 ``nim_engine`` 的期末余额口径、月均余额口径均不同。
        """
        base = self.opening_earning_assets
        return (self.nii / base * 100.0) if base > 0 else 0.0

    @property
    def implied_spread_pct(self) -> float:
        """按本模块口径反算的净利差（百分点）= 资产收益率 − 负债成本率（期初余额口径）。"""
        assets = self.opening_earning_assets
        liabs = self.opening_interest_liabilities
        asset_yield = (self.interest_income_total / assets * 100.0) if assets > 0 else 0.0
        liab_cost = (self.interest_expense_total / liabs * 100.0) if liabs > 0 else 0.0
        return asset_yield - liab_cost

    def to_dict(self, unit: str = "yi", with_items: bool = True) -> dict:
        """转原生 dict（可 JSON 序列化）。

        参数:
            unit: ``"yi"``（亿元，默认）或 ``"yuan"``（元）
            with_items: 是否附带逐项明细
        """
        scale = YI if unit == "yuan" else 1.0
        payload = {
            "unit": "元" if unit == "yuan" else "亿元",
            "months": self.months,
            "interest_income_total": self.interest_income_total * scale,
            "interest_expense_total": self.interest_expense_total * scale,
            "nii": self.nii * scale,
            "avg_earning_assets": self.avg_earning_assets * scale,
            "avg_interest_liabilities": self.avg_interest_liabilities * scale,
            "opening_earning_assets": self.opening_earning_assets * scale,
            "opening_interest_liabilities": self.opening_interest_liabilities * scale,
            "implied_nim_pct": self.implied_nim_pct,
            "implied_spread_pct": self.implied_spread_pct,
            "monthly_income": [v * scale for v in self.monthly_income],
            "monthly_expense": [v * scale for v in self.monthly_expense],
            "monthly_nii": [v * scale for v in self.monthly_nii],
            "warnings": self.warnings,
        }
        if with_items:
            payload["earning_assets"] = [item.to_dict() for item in self.assets]
            payload["interest_liabilities"] = [item.to_dict() for item in self.liabilities]
        return payload


def _sum_by_month(items: Sequence[ItemInterest], months: int) -> List[float]:
    """按月份汇总多个项目的月度利息。"""
    totals = [0.0] * months
    for item in items:
        for index, value in enumerate(item.monthly_interest):
            if index < months:
                totals[index] += value
    return [round(v, 10) for v in totals]


# ============================================================
# 核心计算
# ============================================================
def _item_interest(item: NIIItem, months: int, rate_decimal: float, kind: str) -> ItemInterest:
    """按规则 4/5 计算单项目的月度利息与年度利息。"""
    monthly: List[float] = []
    averages: List[float] = []
    previous = item.opening_balance

    for month_balance in item.month_end_balances[:months]:
        # 规则 4：平均余额 =（上期余额 + 本期月末余额）/ 2
        average = (previous + month_balance) / 2.0
        averages.append(average)
        # 月度利息 = 平均余额 × 年利率 / 12
        monthly.append(average * rate_decimal / 12.0)
        previous = month_balance

    # 规则 5：年度利息 = 12 个月月度利息之和
    annual = sum(monthly)

    return ItemInterest(
        name=item.name,
        code=item.code,
        opening_balance=item.opening_balance,
        annual_rate_pct=item.annual_rate_pct,
        month_end_balances=item.month_end_balances,
        average_balances=tuple(averages),
        monthly_interest=tuple(monthly),
        annual_interest=annual,
        kind=kind,
    )
 

def compute_nii(
    earning_assets: Union[Sequence[Mapping], Sequence[NIIItem]],
    interest_liabilities: Union[Sequence[Mapping], Sequence[NIIItem]],
    *,
    months: int = DEFAULT_MONTHS,
    rate_unit: str = "percent",
    strict: bool = True,
    expected_asset_count: Optional[int] = EXPECTED_EARNING_ASSET_COUNT,
    expected_liability_count: Optional[int] = EXPECTED_INTEREST_LIABILITY_COUNT,
) -> NIIResult:
    """计算净利息收入 NII（规则 1~8 的完整实现）。

    参数:
        earning_assets: 生息资产项目列表（约定 14 项）
        interest_liabilities: 计息负债项目列表（约定 7 项）
        months: 月末余额数组长度，默认 12
        rate_unit: ``"percent"``（默认，4.65 = 4.65%）或 ``"decimal"``（0.0465）
        strict: True 时项目数量与约定不符直接抛错；False 仅告警
        expected_asset_count / expected_liability_count: 期望项目数，
            传 None 可关闭数量校验

    返回:
        :class:`NIIResult`

    异常:
        ValueError: 字段缺失、数组长度不符、项目数量不符（strict=True）
    """
    if months <= 0:
        raise ValueError(f"months 必须为正整数，收到 {months!r}")
    if rate_unit not in ("percent", "decimal"):
        raise ValueError(f"rate_unit 只支持 percent/decimal，收到 {rate_unit!r}")

    assets, warnings_a = parse_items(
        earning_assets,
        months=months,
        label="生息资产项目",
        expected_count=expected_asset_count,
        strict=strict,
    )
    liabilities, warnings_b = parse_items(
        interest_liabilities,
        months=months,
        label="计息负债项目",
        expected_count=expected_liability_count,
        strict=strict,
    )
    warnings = warnings_a + warnings_b

    # 利率统一转小数：百分比口径需 /100
    rate_divisor = 100.0 if rate_unit == "percent" else 1.0

    asset_results: List[ItemInterest] = []
    liability_results: List[ItemInterest] = []
    rate_anomalies: List[str] = []
    negative_items: List[str] = []

    for item, bucket, kind in itertools.chain(
        ((it, asset_results, "asset") for it in assets),
        ((it, liability_results, "liability") for it in liabilities),
    ):
        result = _item_interest(item, months, item.annual_rate_pct / rate_divisor, kind)
        bucket.append(result)

        if min(item.month_end_balances) < 0 or item.opening_balance < 0:
            negative_items.append(item.name)
        if item.annual_rate_pct == 0:
            rate_anomalies.append(item.name)
        elif abs(item.annual_rate_pct) > 20:
            rate_anomalies.append(f"{item.name}({item.annual_rate_pct:g}%)")

    # 规则 6：利息收入合计 = 生息资产年度利息之和
    income_total = sum(item.annual_interest for item in asset_results)
    # 规则 7：利息支出合计 = 计息负债年度利息之和
    expense_total = sum(item.annual_interest for item in liability_results)
    # 规则 8：NII = 收入 − 支出
    nii = income_total - expense_total

    if negative_items:
        warnings.append(f"{len(negative_items)} 个项目存在负余额（按轧差口径计入）：{', '.join(negative_items[:5])}")
    if rate_anomalies:
        warnings.append(f"{len(rate_anomalies)} 个项目利率为 0 或异常（>20%）：{', '.join(rate_anomalies[:5])}")
    if nii < 0:
        warnings.append(f"净利息收入为负（{nii:.4f} 亿元），请复核利率与余额口径")

    return NIIResult(
        interest_income_total=income_total,
        interest_expense_total=expense_total,
        nii=nii,
        assets=asset_results,
        liabilities=liability_results,
        months=months,
        warnings=warnings,
    )


# ============================================================
# 与现有余额矩阵对接
# ============================================================
def build_items_from_balance_matrix(
    balance_matrix: Sequence[Sequence[float]],
    account_codes: Sequence[str],
    params: Optional[Mapping[str, Mapping]] = None,
    *,
    months: int = DEFAULT_MONTHS,
    amount_unit: str = "yuan",
    name_map: Optional[Mapping[str, str]] = None,
    include_zero: bool = False,
) -> Tuple[List[dict], List[dict]]:
    """把「科目 × 月份」余额矩阵拆成 NII 模块所需的两类项目列表。

    数据来源即主链路的 ``balance_matrix_full``（行=科目、列=月份）。
    取第 0 月为「期初余额」，第 1..months 月为「月末余额」；利率取
    ``engine_params_real.json`` 的 ``asset_rate`` / ``liab_rate``（小数 → 百分比）。

    参数:
        balance_matrix: 行=科目、列=月份的余额矩阵
        account_codes: 与矩阵行一一对应的科目编码
        params: 科目参数表（缺省 ``nim_engine.load_nim_params()``）
        months: 需要的月末数，默认 12（矩阵至少要有 months+1 列）
        amount_unit: 矩阵金额单位，``"yuan"``（默认）或 ``"yi"``
        name_map: 科目编码 → 展示名称（缺省用参数表 name）
        include_zero: 是否保留余额全为 0 的科目

    返回:
        ``(earning_assets, interest_liabilities)``，可直接传给 :func:`compute_nii`
        （科目数通常不等于 14/7，调用时请设 ``strict=False``）

    异常:
        ValueError: 矩阵列数不足或行长与编码数不一致
    """
    if len(balance_matrix) != len(account_codes):
        raise ValueError(
            f"balance_matrix 行数({len(balance_matrix)}) 与 account_codes 长度({len(account_codes)}) 不一致"
        )
    if not balance_matrix:
        return [], []

    needed_cols = months + 1
    if len(balance_matrix[0]) < needed_cols:
        raise ValueError(
            f"balance_matrix 至少需要 {needed_cols} 列（期初 + {months} 个月末），实际 {len(balance_matrix[0])} 列"
        )

    if params is None:
        try:
            from nim_engine import load_nim_params as _load  # 复用同一份参数与缓存
        except ImportError:  # 包方式导入
            from .nim_engine import load_nim_params as _load  # type: ignore
        params = _load()

    to_yi = 1.0 if amount_unit == "yi" else 1.0 / YI

    assets: List[dict] = []
    liabilities: List[dict] = []

    for code, row in zip(account_codes, balance_matrix):
        cfg = params.get(code)
        if not cfg:
            continue
        is_ea = bool(cfg.get("is_ea"))
        is_il = bool(cfg.get("is_il"))
        if not (is_ea or is_il):
            continue

        values = [_as_float(v) * to_yi for v in list(row)[:needed_cols]]
        opening, month_ends = values[0], values[1:]
        if not include_zero and opening == 0 and all(v == 0 for v in month_ends):
            continue

        rate_pct = _as_float(cfg.get("asset_rate") if is_ea else cfg.get("liab_rate")) * 100.0
        item = {
            "code": code,
            "name": (name_map or {}).get(code) or cfg.get("name") or code,
            "期初余额": opening,
            "加权平均利率": rate_pct,
            "月末余额": month_ends,
        }
        if is_ea:
            assets.append(item)
        if is_il:
            liabilities.append(item)

    return assets, liabilities


# ============================================================
# 到期余额口径 → 月末余额口径 加工（输入加工层）
# ============================================================
#: 「加工前」项目的到期余额数组键名（中英文兼容）
_MATURITY_KEYS = ("到期余额", "maturity_balances", "maturities", "monthly_maturities")

#: 「加工前」项目的期初余额键名（与 NIIItem 共用）
_OPENING_KEYS = ("期初余额", "opening_balance")


def month_ends_from_maturities(
    opening_balance: float,
    maturity_balances: Sequence[float],
    *,
    months: int = DEFAULT_MONTHS,
) -> List[float]:
    """规则四：由到期余额数组推算 12 个月月末余额。

        月末余额[m] = 期初余额 − Σ(到期余额[1..m])

    即第 1 个月月末余额 = 期初余额 − 第 1 个剩余期限月到期余额；
    第 m 个月月末余额 = 期初余额 − 前 m 个到期余额之和（递减序列）。

    参数:
        opening_balance: 期初余额（亿元）
        maturity_balances: 12 个剩余期限月的到期余额数组（亿元）
        months: 期望月数（默认 12）

    异常:
        ValueError: 到期余额数组长度不等于 months
    """
    opening = _as_float(opening_balance)
    runs = [_as_float(v) for v in (list(maturity_balances) if maturity_balances else [])]
    if len(runs) != months:
        raise ValueError(f"到期余额数组长度应为 {months} 个月，实际 {len(runs)} 个")
    month_ends: List[float] = []
    cumulative = 0.0
    for value in runs:
        cumulative += value
        month_ends.append(opening - cumulative)
    return month_ends


def transform_maturity_item(
    item: Mapping,
    *,
    months: int = DEFAULT_MONTHS,
    index: int = 0,
    label: str = "项目",
) -> dict:
    """加工单个「加工前」项目：到期余额口径 → compute_nii 可用的月末余额口径。

    规则三：``期初余额`` 与 ``加权平均利率``（百分比）原样保留；
    规则四：由 ``到期余额`` 数组推算 ``月末余额``。

    输入支持中英文键：``期初余额``/``opening_balance``、
    ``加权平均利率``/``annual_rate_pct``、``到期余额``/``maturity_balances``；
    其余字段（name/account_code/category 等）原样透传。

    异常:
        TypeError/ValueError: 缺字段或到期余额数组长度不为 months
    """
    if not isinstance(item, Mapping):
        raise TypeError(f"{label}第 {index + 1} 项必须是 dict，实际 {type(item).__name__}")

    _, opening_raw = _pick(item, _OPENING_KEYS)
    if opening_raw is None:
        raise ValueError(f"{label}第 {index + 1} 项缺少「期初余额」字段")
    _, rate_raw = _pick(item, _RATE_KEYS)
    if rate_raw is None:
        raise ValueError(f"{label}第 {index + 1} 项缺少「加权平均利率」字段")
    _, maturity_raw = _pick(item, _MATURITY_KEYS)
    if maturity_raw is None:
        raise ValueError(f"{label}第 {index + 1} 项缺少「到期余额」字段")
    if not isinstance(maturity_raw, (list, tuple)):
        raise ValueError(f"{label}第 {index + 1} 项「到期余额」必须为数组")

    processed = dict(item)  # 透传 name/account_code/category/到期余额 等
    processed["期初余额"] = _as_float(opening_raw)   # 规则三：保持不变
    processed["加权平均利率"] = _as_float(rate_raw)  # 规则三：保持不变（百分比）
    processed["月末余额"] = month_ends_from_maturities(
        processed["期初余额"], maturity_raw, months=months
    )
    return processed


def build_items_from_maturity_schedule(
    pre_earning_assets: Sequence[Mapping],
    pre_interest_liabilities: Sequence[Mapping],
    *,
    months: int = DEFAULT_MONTHS,
    strict: bool = True,
) -> Tuple[List[dict], List[dict]]:
    """加工「加工前」生息资产/计息负债项目列表（到期余额口径）→ 「加工后」列表。

    规则一：输入两个列表（加工前生息资产、加工前计息负债）；
    规则二：分别为 14 个与 7 个项目（``strict=True`` 硬校验，``False`` 记告警）；
    规则三/四：期初余额与加权平均利率不变，月末余额 = 期初余额 − 前 m 个到期余额之和；
    规则五：返回的 (加工后生息资产列表, 加工后计息负债列表) 可直接传入
    :func:`compute_nii`。

    返回:
        (earning_assets, interest_liabilities)

    异常:
        ValueError: 数量不符（strict=True）或某项缺字段/数组长度错误
    """
    assets: List[dict] = []
    liabilities: List[dict] = []
    warnings: List[str] = []

    for pre_list, out_list, expected, label in (
        (pre_earning_assets, assets, EXPECTED_EARNING_ASSET_COUNT, "加工前生息资产项目"),
        (pre_interest_liabilities, liabilities, EXPECTED_INTEREST_LIABILITY_COUNT, "加工前计息负债项目"),
    ):
        items = list(pre_list or [])
        for index, raw in enumerate(items):
            out_list.append(transform_maturity_item(raw, months=months, index=index, label=label))
        if len(items) != expected:
            message = f"{label}应为 {expected} 个，实际 {len(items)} 个"
            if strict:
                raise ValueError(message + "（如需放宽请设 strict=False）")
            warnings.append(message)

        # 告警：累计到期超过期初 → 出现负月末余额
        for item in out_list:
            if any(v < 0 for v in item["月末余额"]):
                warnings.append(
                    f"{item.get('name', item.get('code', '?'))} 月末余额出现负值"
                    f"（累计到期余额超过期初余额）"
                )

    build_items_from_maturity_schedule.last_warnings = warnings  # type: ignore[attr-defined]
    return assets, liabilities


# 加工告警（负月末余额、数量放宽）挂在函数属性上，调用方可读取
build_items_from_maturity_schedule.last_warnings = []  # type: ignore[attr-defined]


# ============================================================
# 完整资产负债表 → 加工前生息资产/计息负债项目列表（过滤分类层）
# ============================================================
#: 账户编码字段的键名（中文键优先，兼容英文/常见变体）
_CODE_KEYS = ("账户编码", "account_code", "code", "科目编码", "科目代码")


def _normalize_account_code(value) -> str:
    """账户编码归一化：去空白；数值型单元格去掉小数点尾巴，避免科学计数法。"""
    if value is None:
        return ""
    if isinstance(value, bool):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    return str(value).strip().replace("\u3000", "")


def build_pre_items_from_balance_sheet(
    balance_sheet: Sequence[Mapping],
    *,
    strict: bool = False,
) -> Tuple[List[dict], List[dict]]:
    """规则 1/2：按「账户编码」从完整资产负债表中过滤出加工前的两类项目列表。

    输入为完整资产负债表列表，每项含：``账户编码``、``期初余额``、
    ``加权平均利率``（百分比）、12 个剩余期限月 ``到期余额`` 数组。
    编码命中 :data:`EARNING_ASSET_ACCOUNT_CODES` 的归入生息资产列表，
    命中 :data:`INTEREST_LIABILITY_ACCOUNT_CODES` 的归入计息负债列表，
    其余（非生息资产、权益、合计行、未知编码）一律过滤。

    规则 3：返回的两个列表可直接传入 :func:`build_items_from_maturity_schedule`，
    进而喂给 :func:`compute_nii`。

    参数:
        balance_sheet: 完整资产负债表项目列表（dict 列表）
        strict: True 时对 14/7 数量做硬校验；False（默认）仅记告警

    返回:
        (加工前生息资产项目列表, 加工前计息负债项目列表)，均按白名单顺序排列

    异常:
        TypeError: 某一项不是字典
        ValueError: strict=True 且数量不符
    """
    if balance_sheet is None:
        balance_sheet = []
    if isinstance(balance_sheet, Mapping):
        raise TypeError("资产负债表必须为列表，不能是单个对象")

    asset_bucket: Dict[str, dict] = {}
    liability_bucket: Dict[str, dict] = {}
    warnings: List[str] = []
    skipped: List[str] = []

    for index, raw in enumerate(balance_sheet):
        if not isinstance(raw, Mapping):
            raise TypeError(f"资产负债表第 {index + 1} 项必须是 dict，实际 {type(raw).__name__}")
        _, code_raw = _pick(raw, _CODE_KEYS)
        code = _normalize_account_code(code_raw)
        name = str(raw.get("name") or raw.get("名称") or raw.get("账户名称") or "").strip()

        if not code:
            skipped.append(f"第{index + 1}行(无账户编码)")
            continue

        if code in EARNING_ASSET_ACCOUNT_CODES:
            bucket = asset_bucket
        elif code in INTEREST_LIABILITY_ACCOUNT_CODES:
            bucket = liability_bucket
        else:
            skipped.append(f"{code} {name}".strip())
            continue

        if code in bucket:
            warnings.append(f"账户编码 {code} 重复出现，保留首次出现的项目")
            continue
        bucket[code] = dict(raw)

    pre_assets = [asset_bucket[c] for c in EARNING_ASSET_ACCOUNT_CODES if c in asset_bucket]
    pre_liabilities = [
        liability_bucket[c] for c in INTEREST_LIABILITY_ACCOUNT_CODES if c in liability_bucket
    ]

    for items, expected, label in (
        (pre_assets, EXPECTED_EARNING_ASSET_COUNT, "加工前生息资产项目"),
        (pre_liabilities, EXPECTED_INTEREST_LIABILITY_COUNT, "加工前计息负债项目"),
    ):
        if len(items) != expected:
            message = f"{label}应为 {expected} 个，实际 {len(items)} 个"
            if strict:
                raise ValueError(message + "（如需放宽请设 strict=False）")
            warnings.append(message)

    build_pre_items_from_balance_sheet.last_warnings = warnings  # type: ignore[attr-defined]
    build_pre_items_from_balance_sheet.last_skipped = skipped    # type: ignore[attr-defined]
    return pre_assets, pre_liabilities


# 过滤结果元信息（被过滤行、告警）挂在函数属性上，调用方可读取
build_pre_items_from_balance_sheet.last_warnings = []  # type: ignore[attr-defined]
build_pre_items_from_balance_sheet.last_skipped = []   # type: ignore[attr-defined]


# ============================================================
# 展示
# ============================================================
def format_report(result: NIIResult, *, top_n: Optional[int] = None) -> str:
    """渲染文本报表（汇总 + 逐项年度利息）。

    参数:
        result: :class:`NIIResult`
        top_n: 只显示年度利息绝对值最大的 N 项（None = 全部）
    """
    lines: List[str] = []
    lines.append("=" * 96)
    lines.append("净利息收入（NII）计算报告")
    lines.append("=" * 96)
    lines.append(
        f"  {'项目':<26}{'期初余额(亿)':>14}{'月均余额(亿)':>14}{'加权利率%':>11}{'年度利息(亿)':>14}"
    )
    lines.append("-" * 96)

    def _dump(title: str, items: Sequence[ItemInterest]) -> None:
        lines.append(f"[{title}]")
        rows = list(items)
        if top_n is not None:
            rows = sorted(rows, key=lambda x: abs(x.annual_interest), reverse=True)[:top_n]
        for item in rows:
            lines.append(
                f"  {item.name[:24]:<26}{item.opening_balance:>14,.2f}"
                f"{item.mean_balance:>14,.2f}{item.annual_rate_pct:>11.4f}{item.annual_interest:>14,.4f}"
            )
        total = sum(x.annual_interest for x in items)
        lines.append(f"  {'小计':<26}{'':>14}{'':>14}{'':>11}{total:>14,.4f}")
        lines.append("-" * 96)

    _dump(f"生息资产 {len(result.assets)} 项 · 利息收入", result.assets)
    _dump(f"计息负债 {len(result.liabilities)} 项 · 利息支出", result.liabilities)

    lines.append(f"  利息收入合计 : {result.interest_income_total:>14,.4f} 亿元")
    lines.append(f"  利息支出合计 : {result.interest_expense_total:>14,.4f} 亿元")
    lines.append(f"  净利息收入   : {result.nii:>14,.4f} 亿元   ({result.nii * YI:,.2f} 元)")
    lines.append(f"  反算 NIM     : {result.implied_nim_pct:>14.4f} %（NII/生息资产期初余额总和）")
    lines.append(f"  反算净利差   : {result.implied_spread_pct:>14.4f} %")

    if result.warnings:
        lines.append("-" * 96)
        for warn in result.warnings:
            lines.append(f"  [告警] {warn}")
    lines.append("=" * 96)
    return "\n".join(lines)


# ============================================================
# 自检 / 演示
# ============================================================
def _demo() -> None:
    """构造 14 项生息资产 + 7 项计息负债的样例，跑通规则 1~8。"""
    asset_template = [
        ("现金及存放中央银行款项", 3200.0, 1.55),
        ("存放同业款项", 1500.0, 2.10),
        ("拆出资金", 900.0, 2.35),
        ("买入返售金融资产", 1200.0, 2.05),
        ("交易性金融资产（债券）", 2600.0, 3.10),
        ("债权投资（AC 债券）", 4200.0, 3.35),
        ("其他债权投资（FVOCI 债券）", 3300.0, 3.25),
        ("对公贷款", 20000.0, 4.65),
        ("个人贷款", 10000.0, 4.85),
        ("票据贴现", 1800.0, 2.80),
        ("应收融资租赁款", 1100.0, 4.20),
        ("存放联行款项", 700.0, 2.00),
        ("衍生金融资产（生息部分）", 300.0, 1.90),
        ("其他生息资产", 600.0, 3.60),
    ]
    liability_template = [
        ("向中央银行借款", 2500.0, 1.85),
        ("同业及其他金融机构存放款项", 3000.0, 2.20),
        ("拆入资金", 1200.0, 2.10),
        ("卖出回购金融资产款", 1800.0, 2.05),
        ("吸收存款（活期）", 8000.0, 0.95),
        ("吸收存款（定期）", 14000.0, 2.75),
        ("应付债券（含同业存单）", 6000.0, 2.90),
    ]

    def _make(template, growth: float):
        items = []
        for name, opening, rate in template:
            step = opening * growth / 12.0
            items.append(
                {
                    "name": name,
                    "期初余额": opening,
                    "加权平均利率": rate,
                    "月末余额": [round(opening + step * (m + 1), 2) for m in range(12)],
                }
            )
        return items

    assets = _make(asset_template, 0.06)      # 资产年内扩表 6%
    liabilities = _make(liability_template, 0.04)  # 负债年内增 4%

    result = compute_nii(assets, liabilities)
    print(f"nii_engine v{__version__} 自检（生息资产 {len(assets)} 项 / 计息负债 {len(liabilities)} 项）")
    print()
    print(format_report(result, top_n=5))

    # 单项目手工验算（规则 4）
    first = result.assets[0]
    manual = (first.opening_balance + first.month_end_balances[0]) / 2 * first.annual_rate_pct / 100 / 12
    print(f"\n  规则4 手工验算：{manual:.10f} vs 引擎 {first.monthly_interest[0]:.10f}"
          f"  → {'一致' if abs(manual - first.monthly_interest[0]) < 1e-12 else '不一致'}")
    print(f"  规则5 校验：月度利息之和 {sum(first.monthly_interest):.10f} vs 年度利息 {first.annual_interest:.10f}")
    print(f"  逐项加总校验：{'一致' if abs(sum(sum(i.monthly_interest) for i in result.assets) - result.interest_income_total) < 1e-9 else '不一致'}")


if __name__ == "__main__":
    _demo()
