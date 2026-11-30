# -*- coding: utf-8 -*-
"""src/indicators.py — T0 基准表加载 / 摆布方案构建（20261130 清理版）

唯一职责：
  - load_base_bs：从 BmdRuntime 的 T0 layout 读取 12 个受控账户与固定账户余额；
  - build_plan：决策倍率 x + 基准表 → 12 个决策账户的摆布方案（亿元）。

旧 prcp_engine T0 / engine_params.csv / gpt_basic 回退已于 20261130 删除。
"""
from __future__ import annotations

from typing import Dict

from config import DYNAMIC_ITEMS, DYNAMIC_MAP

WAN = 1e8  # 元 → 亿元


def load_base_bs() -> Dict:
    """基准资产负债表（决策变量科目规模，亿元）。

    以 BmdRuntime 的 T0 layout 为唯一口径：
    - 12 个动态科目 = BMD model_controlled 账户 T0 余额；
    - 固定科目 = BMD 账户中非动态、非权益账户；
    - 权益 = 资产 + 现金 − 负债。
    BMD 资源缺失时直接抛错，不再回退旧底表。
    """
    from src.common_bmd import get_service
    from src.common_bmd.actions import decision_accounts

    layout = get_service().layout
    yi = WAN
    codes_dyn = set(decision_accounts(layout))
    accounts = layout.get("accounts", [])
    balances = {str(a["account_code"]): float(a.get("balance") or 0.0)
                for a in accounts}
    side_by_code = {str(a.get("account_code")): a.get("side") for a in accounts}

    bs: Dict[str, Dict] = {}
    for it in DYNAMIC_ITEMS:
        sids = DYNAMIC_MAP.get(it["key"], [])
        total = sum(balances.get(s, 0.0) for s in sids)
        bs[it["key"]] = {
            "side": it["side"], "category": "dynamic",
            "scale": total / yi, "rate": 0.0, "risk_weight": 0.0, "duration": 0.0,
        }

    for code, bal in balances.items():
        if code in codes_dyn or code == "S030000000000":
            continue
        bs[code] = {
            "side": "asset" if side_by_code.get(code) == "A" else "liab",
            "category": "fixed",
            "scale": bal / yi, "rate": 0.0, "risk_weight": 0.0, "duration": 0.0,
        }

    assets = (sum(balances.get(s, 0.0) for s in balances if str(s).startswith("S01"))
              + float(layout.get("cash") or 0.0))
    liabs = sum(balances.get(s, 0.0) for s in balances if str(s).startswith("S02"))
    bs["equity"] = {
        "side": "equity", "category": "dynamic",
        "scale": (assets - liabs) / yi,
        "rate": 0.0, "risk_weight": 0.0, "duration": 0.0,
    }
    return bs


def build_plan(base_bs, x):
    """决策向量 x → 12 类摆布方案（亿元），固定科目取基准。"""
    plan = {}
    for i, item in enumerate(DYNAMIC_ITEMS):
        if i >= len(x):
            # 最后一个是所有者权益，不参与优化倍率，取基准值
            plan[item["key"]] = base_bs[item["key"]]["scale"]
        else:
            plan[item["key"]] = base_bs[item["key"]]["scale"] * x[i]
    for key, info in base_bs.items():
        if info["category"] == "fixed":
            plan[key] = info["scale"]
    liab_sum = sum(plan[k] for k in base_bs if base_bs[k]["side"] == "liab")
    equity = plan.get("equity", base_bs["equity"]["scale"])
    asset_ex_cash = sum(plan[k] for k in base_bs
                        if base_bs[k]["side"] == "asset" and k != "cash_nonearning")
    plan["cash_nonearning"] = liab_sum + equity - asset_ex_cash
    return plan
