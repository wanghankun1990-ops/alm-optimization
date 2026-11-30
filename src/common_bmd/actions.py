# -*- coding: utf-8 -*-
"""12 个决策倍率 -> BMD 需要的 12x65 逐月动作。

口径（20261127）：
- 12 个受控账户与 BMD config 的 model_controlled 账户一一对应；
- 动作是“月度新增金额”，单位人民币元；BMD EngineSession 内部再 /1e6；
- BMD AccountEngine 只接受非负本金，因此 ratio<=1 时动作置 0，余额靠自然到期下降；
  ratio>1 的新增按月均摊到 65 桶；
- BMD 输出 action_matrix_12x65_CNY 是 12 个月累计，本模块同时保留逐月张量。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

BUCKET_RANGES: Tuple[Tuple[int, int], ...] = (
    tuple((m - 1, m) for m in range(1, 61))
    + ((60, 120), (120, 180), (180, 240), (240, 300), (300, 360))
)
BUCKET_LABELS: Tuple[str, ...] = (
    tuple(f"{m}M" for m in range(1, 61))
    + ("10Y", "15Y", "20Y", "25Y", "30Y")
)
BUCKET_COUNT = 65


def decision_accounts(layout: Dict) -> List[str]:
    """BMD config/T0 中标记为 model_controlled 的 12 个账户。"""
    return [str(a["account_code"]) for a in layout.get("accounts", [])
            if a.get("model_controlled")]


def t0_balance_yuan(layout: Dict, code: str) -> float:
    for a in layout.get("accounts", []):
        if str(a.get("account_code")) == str(code):
            return float(a.get("balance") or 0.0)
    return 0.0


def _weights_for_action(layout: Dict, code: str, total: float, buckets: int) -> np.ndarray:
    if total >= 0:
        return np.full(buckets, 1.0 / buckets, dtype=np.float64)
    principal = None
    for a in layout.get("accounts", []):
        if str(a.get("account_code")) == str(code):
            principal = a.get("remaining_principal_65")
            break
    if principal is not None and len(principal) == buckets:
        w = np.asarray([max(0.0, float(v)) for v in principal], dtype=np.float64)
        s = float(w.sum())
        if s > 0:
            return w / s
    return np.full(buckets, 1.0 / buckets, dtype=np.float64)


def monthly_ratios_from_shape(base_ratios: Sequence[float],
                              monthly_shape: Optional[Dict] = None) -> np.ndarray:
    """把 12 个年度倍率（或 two_segment 的 24 维形状）展开为 12x12 月度倍率。

    返回 shape [12 账户, 12 月]。two_segment 时前 6 月用 early、后 6 月用 late；
    none 时 12 个月都使用年度倍率。
    """
    base = np.asarray(list(base_ratios)[:12], dtype=np.float64)
    if base.size != 12:
        raise ValueError(f"需要 12 个倍率，收到 {base.size}")
    shape = monthly_shape or {}
    if str(shape.get("mode", "none")).lower() != "two_segment":
        return np.repeat(base[:, None], 12, axis=1)
    early = np.asarray(list(shape.get("early") or [])[:12], dtype=np.float64)
    late = np.asarray(list(shape.get("late") or [])[:12], dtype=np.float64)
    if early.size != 12 or late.size != 12:
        raise ValueError("two_segment 需要 early/late 各 12 个倍率")
    return np.concatenate([np.repeat(early[:, None], 6, axis=1),
                           np.repeat(late[:, None], 6, axis=1)], axis=1)


def build_action_tensor(ratios: Sequence[float],
                        layout: Dict,
                        horizon: int = 12,
                        monthly_shape: Optional[Dict] = None,
                        scenario_count: int = 1) -> Tuple[torch.Tensor, List[Dict]]:
    """返回 (动作张量 [12月, S情景, 12账户, 65桶] 元, 逐月明细)。

    12 个倍率按 BMD model_controlled 账户顺序对齐；动作是相对 T0 的累计变化
    （ratio=1.5 表示期末余额变为 T0 的 1.5 倍），在 horizon 个月内均摊。
    """
    codes = decision_accounts(layout)
    if len(codes) != 12:
        raise ValueError(f"BMD 受控账户应为 12 个，实际 {len(codes)}")
    month_ratios = monthly_ratios_from_shape(ratios, monthly_shape)
    actions = np.zeros((horizon, len(codes), BUCKET_COUNT), dtype=np.float64)
    detail: List[Dict] = []
    for m in range(horizon):
        row = {"month": m + 1, "items": []}
        for i, code in enumerate(codes):
            t0 = t0_balance_yuan(layout, code)
            target_ratio = float(month_ratios[i, m])
            # BMD AccountEngine 只接受非负新增本金，不能表达“主动卖出”。
            # ratio<1 时动作置 0，由 T0 自然到期下降近似；ratio>1 才做新增。
            if target_ratio <= 1.0:
                total_delta = 0.0
                monthly_delta = 0.0
                action_note = "BMD 只接受新增本金；ratio<=1 置零，余额靠自然到期"
            else:
                total_delta = t0 * (target_ratio - 1.0)
                monthly_delta = total_delta / float(horizon)
                action_note = "新增本金按月均摊"
            weights = _weights_for_action(layout, code, monthly_delta, BUCKET_COUNT)
            actions[m, i, :] = monthly_delta * weights
            row["items"].append({
                "account_code": code,
                "account_name": next((a.get("name") for a in layout.get("accounts", [])
                                      if a.get("account_code") == code), code),
                "ratio": round(target_ratio, 6),
                "t0_balance_yi": round(t0 / 1e8, 4),
                "monthly_increment_yi": round(float(monthly_delta) / 1e8, 4),
                "cum_increment_yi": round(float(total_delta * (m + 1) / horizon) / 1e8, 4),
                "bmd_action_note": action_note,
            })
        detail.append(row)
    # [month, scenario, account, bucket]；session.step 时取 tensor[month]
    tensor = torch.as_tensor(actions, dtype=torch.float64).unsqueeze(1)
    if scenario_count > 1:
        tensor = tensor.repeat(1, scenario_count, 1, 1)
    return tensor, detail
