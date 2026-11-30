# -*- coding: utf-8 -*-
"""路线 B：BMD 策略推理适配层（公共组件进程内调用，无子进程）。

本文件只做适配：公共组件返回统一 canonical 结构，engines / API 直接使用。
BMD 的 12×65 动作、现金流、指标、评分全部来自 `src.common_bmd`。
"""
from __future__ import annotations

from config import DYNAMIC_ITEMS


def run_dl_route(targets, base_bs, options=None, progress_cb=None):
    """BMD 路线：公共组件负责现金流 + 指标 + 评分；这里只补 x/plan 展示字段。"""
    from src.common_bmd.api import evaluate_policy
    from src.indicators import build_plan

    result = evaluate_policy(options or {})
    x = [1.0] * len(DYNAMIC_ITEMS)
    result["plan"] = build_plan(base_bs, x)
    result["x"] = x
    result["source"] = "dl"
    result["refined"] = False
    result["start_score"] = result.get("score")
    result["score_gain"] = 0.0
    result["slsqp"] = None
    result["baseline_dl"] = None
    result["note"] = "路线B：BMD 12 个月策略推理，现金流/指标/评分统一由公共组件返回。"
    return result
