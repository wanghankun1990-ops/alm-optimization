# -*- coding: utf-8 -*-
"""公共组件对算法层暴露的函数入口。

算法层只保留搜索：这里负责把 12 个倍率变成 BMD 动作，调用进程内 BMD 服务，
返回统一的 indicators / monthly / score / grade / detail。
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

from .service import get_service


def scenarios_from_options(options: Optional[Dict]):
    options = options or {}
    raw = options.get("scenarios")
    if raw is None:
        raw = options.get("scenario")
    if raw is None:
        return None
    if isinstance(raw, (list, tuple, set)):
        return tuple(int(v) for v in raw)
    return (int(raw),)


def evaluate_plan(base_bs=None, full: Optional[Sequence[float]] = None,
                  targets: Optional[Dict] = None, opts: Optional[Dict] = None) -> Dict:
    """与旧 algorithms.evaluate_plan 同签名。

    base_bs 保留兼容但不参与计算（基准底表由 service 内部会话缓存读取）；
    targets 只做“目标对照”：不进入评分与目标函数，仅在
    engines._enrich_best 里生成 target_gap / suggestions 供展示。
    """
    options = opts or {}
    ratios = [float(v) for v in (full or [1.0] * 12)[:12]]
    service = get_service(scenarios_from_options(options))
    return service.evaluate_ratios(ratios, options=options)


def evaluate_policy(options: Optional[Dict] = None) -> Dict:
    """BMD 推理路径：BMD policy 生成动作，走同一个公共组件的指标/评分。"""
    service = get_service(scenarios_from_options(options))
    return service.evaluate_policy(options=options)
