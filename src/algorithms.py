# -*- coding: utf-8 -*-
"""
src/algorithms.py — 算法引擎（Demo 版）

对齐文档“综合算法”（20261119 方案 B）：
  粗筛：ACOR 连续蚁群 / DE 差分进化 / jSO 全局搜索（三路都保留）
  精修：三源合并 Top 起点后，共用一次 SLSQP 非线性规划局部精修
  输出：多套“大概的好区域”精修后的候选资负摆布方案

技术参数（对齐文档推荐值）：
  ACOR：蚂蚁数 m=20，精英档案 k=5，高斯核宽度 ξ=0.5，
        信息素挥发 ρ=0.08，精英权重因子 q=0.25，MaxIter=15，patience=3
  DE  ：种群 NP=12（方案 B 降预算），缩放因子 F=0.6，交叉概率 CR=0.75，MaxIter=5
  jSO ：NP=14，max_eval=120，p=0.11，H=6，min_np=4，ACOR Top 解热启动
  SLSQP：MaxIter=1，ftol=1e-3，top_n=3（ACOR/DE/jSO 各 1 个起点）
"""

import logging
import math

import numpy as np
from scipy.optimize import differential_evolution, minimize

from config import DYNAMIC_ITEMS, MONTHLY_SHAPE_ITEMS, EVE_PASS_THRESHOLD
from src.scoring.scoring_v143_data import SEGMENTS_V143
from src.indicators import build_plan

logger = logging.getLogger(__name__)

# ---------------- 参数（对齐文档） ----------------
ACOR_P = {"m": 20, "k": 5, "xi": 0.5, "q": 0.25, "max_iter": 15,
          "warm_start": 1, "xi_decay": 1, "patience": 3,
          "early_stop_tol": 0.5}
DE_P = {"np": 12, "f": 0.6, "cr": 0.75, "max_iter": 5, "tol": 1e-6}
# jSO（L-SHADE 变体）：自适应 F/CR + current-to-pbest/1 + 外部存档 + 种群随评估次数收缩
# 说明：jSO 不是 scipy 自带算法，以下参数由本实现定义；max_eval 是主停止条件。
JSO_P = {"np": 14, "max_eval": 120, "max_iter": 30, "p": 0.11, "h": 6,
         "archive_rate": 1.0, "f0": 0.5, "cr0": 0.5, "min_np": 4,
         "warm_start": 1, "seed": 42, "use_archive": 1}
SLSQP_P = {"max_iter": 1, "ftol": 1e-3, "top_n": 3}

PENALTY_BIG = 1e12  # 管线失败/无法评分的目标函数惩罚值（必须大于正常 obj 量级）
# 月度形状的可行性罚：负债 late < early 会让后半段出现负增量，
# 与“负债只允许新增”冲突，按百分点轻罚，保持年度评分优先。
SHAPE_PENALTY_PER_PCT = 20.0
# 评分优先系数：0.01 分 = 10000 罚分，大于红线/EVE 罚项的最大差异。
# 这样 obj 先比四指标评分，罚项只在评分相同时做 tie-breaker。
SCORE_DOMINANCE = 1_000_000.0

# 评分红线与搜索软惩罚必须同源：直接取 v14.3 评分表每条规则的第一段上界
# （该段为 0 分红线段）。这样评分已经 0 分的方案，搜索也会同时被红线惩罚。
SCORE_RED_LINES = {
    "lcr": float(SEGMENTS_V143["LCR"][0][1]),
    "nsfr": float(SEGMENTS_V143["NSFR"][0][1]),
    "car": float(SEGMENTS_V143["CAR"][0][1]),
    "roe": float(SEGMENTS_V143["ROE"][0][1]),
}

# 红线缺口按“百分点”罚：LCR 1.20→1.10 为 10pp，罚 200；
# CAR 0.11→0.10 为 1pp，罚 20；避免旧版按小数乘系数导致惩罚几乎为 0。
SOFT_PENALTY_PER_PCT = {
    "lcr": 20.0,
    "nsfr": 20.0,
    "car": 20.0,
    "roe": 20.0,
}

# EVE 只做独立风险约束：低于阈值不进入日常梯度；超过阈值加固定重罚。
# 默认阈值取 config.EVE_PASS_THRESHOLD=0.60（60%，与 targets.eve 对齐），可用
# options.engine_pre_params.eve_pass_threshold 覆盖（唯一允许覆盖的前置参数）。
EVE_BREACH_PENALTY = 1000.0


def _eve_threshold_pct(options=None):
    """EVE 阈值统一转百分数。配置口径 0.60 表示 60%。"""
    opts = options or {}
    ep = opts.get("engine_pre_params") or {}
    raw = ep.get("eve_pass_threshold", EVE_PASS_THRESHOLD)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = float(EVE_PASS_THRESHOLD)
    # 兼容两种入参：0.60（小数）和 60（百分数）
    return value * 100.0 if value <= 1.0 else value


def _resolve_score_red_lines(options=None):
    """评分红线 + 更严格的前台覆盖（只允许收紧，不允许放宽到评分红线以下）。"""
    opts = options or {}
    raw = opts.get("red_lines") or {}
    out = dict(SCORE_RED_LINES)
    for code, key in (("lcr", "lcr_min"), ("nsfr", "nsfr_min"),
                      ("car", "car_min"), ("roe", "roe_min")):
        if key in raw:
            try:
                out[code] = max(out[code], float(raw[key]))
            except (TypeError, ValueError):
                pass
    return out


def _red_line_soft_penalty(ind, options=None):
    """红线缺口软惩罚：单位统一为百分点，与 v14.3 评分红线同源。"""
    rl = _resolve_score_red_lines(options)
    p = 0.0
    for code in ("lcr", "nsfr", "car", "roe"):
        value = float(ind.get(code, 0.0) or 0.0)
        gap_pp = max(0.0, (rl[code] - value) * 100.0)
        p += gap_pp * SOFT_PENALTY_PER_PCT[code]

    # 结构约束：新旧管线有 ldr / interbank_ratio 才生效
    raw = (options or {}).get("red_lines") or {}
    if "ldr" in ind and "ldr_max" in raw:
        p += max(0.0, (float(ind["ldr"]) - float(raw["ldr_max"])) * 100.0) * 10.0
    if "interbank_ratio" in ind and "interbank_liab_ratio_max" in raw:
        p += max(0.0, (float(ind["interbank_ratio"])
                       - float(raw["interbank_liab_ratio_max"])) * 100.0) * 10.0

    # EVE 独立风险约束：超过阈值才固定重罚，不做连续梯度
    eve_pct = float(ind.get("eve", 0.0) or 0.0)
    if eve_pct > _eve_threshold_pct(options):
        p += EVE_BREACH_PENALTY
    return p


def _monthly_red_line_penalty(detail, options=None):
    """月度软红线罚（不淘汰方案，只在评分相同时做 tie-breaker）。

    检查口径：
    - CAR/LCR/NSFR 每个月末快照，低于阈值按缺口百分点罚；
    - ROE 是自周期起点的累计值，只查 M12 绝对下限（不能每月设同一绝对下限）；
    - ROE 环比跌幅：M2..M12 任一月相对上月跌幅超过 roe_drop_max_pp 按超出部分罚；
    - 月度形状可行性：负债 late < early 会导致后半段负增量被截 0，按缺口轻罚。
    罚项规模远小于 SCORE_DOMINANCE，不会改变“评分优先”的排序。
    """
    cfg = (options or {}).get("monthly_red_lines") or {}
    try:
        enabled = int(cfg.get("enabled", 0) or 0)
    except (TypeError, ValueError):
        enabled = 0
    if not enabled:
        return 0.0
    re_info = (detail or {}).get("real_engine") or {}
    monthly = re_info.get("monthly") or {}
    penalty_per_pct = float(cfg.get("penalty_per_pct", 20.0) or 20.0)
    roe_penalty_per_pct = float(cfg.get("roe_drop_penalty_per_pct", 20.0) or 20.0)

    def _vals(key):
        vals = monthly.get(key) or []
        return [float(v) for v in vals if v is not None]

    p = 0.0
    for key, floor_key in (("car", "car_min"), ("lcr", "lcr_min"), ("nsfr", "nsfr_min")):
        floor = float(cfg.get(floor_key, 0.0) or 0.0)
        for v in _vals(key):
            p += max(0.0, (floor - v) * 100.0) * penalty_per_pct

    roe_path = _vals("roe")
    roe_min = float(cfg.get("roe_min_m12", 0.0) or 0.0)
    if roe_path and roe_path[-1] < roe_min:
        p += (roe_min - roe_path[-1]) * 100.0 * roe_penalty_per_pct
    drop_max_pp = float(cfg.get("roe_drop_max_pp", 2.0) or 0.0)
    for prev, cur in zip(roe_path[:-1], roe_path[1:]):
        drop_pp = (prev - cur) * 100.0
        p += max(0.0, drop_pp - drop_max_pp) * roe_penalty_per_pct

    shape = re_info.get("monthly_shape") or {}
    if str(shape.get("mode", "")) == "two_segment":
        early = shape.get("early") or []
        late = shape.get("late") or []
        liab_keys = {d["key"] for d in DYNAMIC_ITEMS if d.get("side") == "liab"}
        shape_keys = [d["key"] for d in DYNAMIC_ITEMS if d["key"] != "equity"]
        for key in liab_keys:
            if key not in shape_keys:
                continue
            i = shape_keys.index(key)
            if i < len(early) and i < len(late):
                p += max(0.0, (float(early[i]) - float(late[i])) * 100.0) * SHAPE_PENALTY_PER_PCT
    return p


def _search_objective(ind, score, options=None, detail=None):
    """搜索目标（越小越好）：评分优先，罚项仅做同分 tie-breaker。

    ROE 已经是 v14.3 四指标评分的一部分，不再另设 τ 二次罚。
    obj = (500 - score) * SCORE_DOMINANCE + 年度红线/EVE 罚 + 月度软红线罚

    - score = v14.3 四指标规则分（LCR/NSFR/CAR/ROE）；
    - 任何评分下降都会被 SCORE_DOMINANCE 放大，优先于罚项变化；
    - 红线/EVE/月度红线只在评分相同时决定取舍。
    """
    if "__pipeline_error__" in ind:
        return PENALTY_BIG
    if isinstance(detail, dict) and detail.get("red_line"):
        return PENALTY_BIG
    return ((500.0 - float(score)) * SCORE_DOMINANCE
            + _red_line_soft_penalty(ind, options)
            + _monthly_red_line_penalty(detail, options))



# ------------------------------------------------------------
# 决策变量可配置化：决策中心可把部分科目设为"固定值"（不参与算法优化）
#   options.decision_vars: {key: {mode: "dynamic"|"fixed", value: 倍率}}
#   默认全部 dynamic（与旧版行为一致）；fixed 的科目不进决策向量
# ------------------------------------------------------------
def _shape_mode(options=None):
    return str(((options or {}).get("monthly_shape") or {}).get("mode", "none")).lower()


def _resolve_decision_vars(options=None):
    """解析 decision_vars / monthly_shape → (dyn_keys, fixed_map, error)。

    普通模式：dyn_keys = 12 个年度倍率 key（按 DYNAMIC_ITEMS 顺序）。
    two_segment：dyn_keys = 每个动态账户的 early/late 两个 key，共 24 维；
                 fixed 账户的 early=late=固定倍率，equity 固定。
    """
    opts = options or {}
    dv = opts.get("decision_vars") or {}
    shape_mode = _shape_mode(opts)
    dyn_keys, fixed_map = [], {}
    for it in DYNAMIC_ITEMS:
        key = it["key"]
        if key == "equity":
            fixed_map[key] = 1.0
            continue
        cfg = dv.get(key) or {}
        if str(cfg.get("mode", "dynamic")) == "fixed":
            try:
                fixed_map[key] = float(cfg.get("value", 1.0))
            except (TypeError, ValueError):
                fixed_map[key] = 1.0
        elif shape_mode == "two_segment":
            dyn_keys.extend([f"{key}__early", f"{key}__late"])
        else:
            dyn_keys.append(key)
    if not dyn_keys:
        return [], fixed_map, "至少保留 1 个决策变量为算法优化（当前全部固定）"
    return dyn_keys, fixed_map, None


def _to_full_x(x, dyn_keys, fixed_map):
    """普通模式：动态维度向量 → 完整 13 维决策向量（fixed 位填固定倍率）。"""
    full, di = [], 0
    for it in DYNAMIC_ITEMS:
        if it["key"] in fixed_map:
            full.append(fixed_map[it["key"]])
        else:
            full.append(float(x[di]))
            di += 1
    return np.array(full)


def _decode_x(x, dyn_keys, fixed_map, options=None):
    """优化向量 → (年度倍率 full_13, monthly_shape)。

    two_segment 模式下 x 是 24 维（每个账户 early/late）；full_13 的 12 个年度倍率
    取 late（M12 累计 = late），equity 固定。普通模式 monthly_shape=None。
    """
    if _shape_mode(options) != "two_segment":
        return _to_full_x(x, dyn_keys, fixed_map), None
    idx = {k: i for i, k in enumerate(dyn_keys)}
    early, late = [], []
    for it in DYNAMIC_ITEMS:
        key = it["key"]
        if key == "equity":
            continue
        if key in fixed_map:
            e = l = float(fixed_map[key])
        else:
            e = float(x[idx[f"{key}__early"]])
            l = float(x[idx[f"{key}__late"]])
        # 负债账户后半段负月增会被引擎截 0；为保证 M12 累计能到 late，
        # 在 decode 层把负债 late 投影到不低于 early（资产仍允许 late<early）。
        if it["side"] == "liab" and l < e:
            l = e
        early.append(e)
        late.append(l)
    full = np.array(late + [float(fixed_map.get("equity", 1.0))], dtype=float)
    shape = {"mode": "two_segment", "early": early, "late": late}
    return full, shape


def _opts_with_shape(opts, shape):
    if not shape:
        return opts
    out = dict(opts or {})
    out["monthly_shape"] = shape
    return out


# ------------------------------------------------------------
# 目标函数：方案 A（搜索目标 = 最终评分口径）
# obj = 500 - score + 统一红线惩罚；红线阈值与 v14.3 评分表同源。
# EVE 不进入日常梯度，只在超过 eve_pass_threshold 时固定重罚。
# 最终候选仍做结构硬校验；四条评分红线不淘汰方案，由 0 分 + 软惩罚表达。
# ------------------------------------------------------------
def _fmt_ind(ind):
    """指标字典格式化（小数 4 位，整型归整，保证 JSON 可序列化）。"""
    out = {}
    for k, v in ind.items():
        if isinstance(v, (float, np.floating)):
            out[k] = round(float(v), 4)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def _fmt_detail(detail):
    """评分明细递归转原生类型（含 numpy.bool 等，保证 JSON 可序列化）。"""
    return _fmt_engine(detail)


def _fmt_engine(engine):
    """五大引擎中间量/评分明细递归转原生类型（numpy 标量 → float/int/bool）。"""
    def _nat(o):
        if isinstance(o, dict):
            return {k: _nat(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_nat(v) for v in o]
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, (np.floating, float)):
            return round(float(o), 4)
        if isinstance(o, (np.integer, int)):
            return int(o)
        return o
    return _nat(engine)


def _trace_summary(ev):
    """粗筛 trace 只保留展示字段，避免把矩阵带进缓存。"""
    return {k: ev.get(k) for k in
            ("ind", "score", "detail", "grade", "engine", "plan_table")}


def _eval_key(x):
    return tuple(np.round(np.asarray(x, dtype=float), 8).tolist())


def _trace_from_cache(cache, x, base_bs, targets, opts, dyn_keys, fixed_map):
    """从 make_objective 缓存取 trace 摘要；缓存未命中才补一次完整评估。"""
    key = _eval_key(x)
    hit = cache.get(key) if cache is not None else None
    if hit is not None and len(hit) >= 3:
        return hit[2], None
    full, shape = _decode_x(np.asarray(x, dtype=float), dyn_keys, fixed_map, opts)
    ev = evaluate_plan(base_bs, full, targets, _opts_with_shape(opts, shape))
    summary = _trace_summary(ev)
    if cache is not None:
        cache[key] = (float(_search_objective(ev["ind"], ev["score"], opts, ev.get("detail"))),
                      float(ev["score"]), summary)
    return summary, full


def evaluate_plan(base_bs, full, targets, opts=None):
    """公共管线评估：决策向量 full(13 维倍率) → BMD 现金流 + 指标 + 评分。

    20261127 起不再调用算法自己的 run_real_cashflow / 指标函数；12 个倍率由
    公共组件转成 BMD 12×65 逐月动作，按默认 [21,16] 两情景取平均。
    """
    opts = opts or {}
    ratios_12 = [float(full[i]) for i in range(12)]

    try:
        from .common_bmd.api import evaluate_plan as _evaluate_bmd
        result = dict(_evaluate_bmd(base_bs, ratios_12, targets, opts))
        result["ind"] = result.get("indicators") or {}
        return result
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning("BMD 公共组件评估失败: %s", e)
        ind = {"__pipeline_error__": "{}: {}".format(type(e).__name__, e)}
        return {
            "ind": ind, "score": 0.0, "detail": {}, "grade": "D",
            "engine": {}, "plan": {}, "plan_table": [], "monthly": {},
            "monthly_actions": [], "matrix_12x64": [], "matrix_12x65": [],
            "final_bs_matrix": [], "balance_matrix_full": [],
        }


def make_objective(base_bs, targets, options=None,
                   dyn_keys=None, fixed_map=None, score_sink=None):
    """构造搜索用连续适应度函数 obj(x)。

    默认 obj = (500 - 四指标规则分) × 1000000 + 红线/EVE 罚（越小越好）。
    - 真实评分 = v14.3 四指标加权分（LCR/NSFR/CAR/ROE）；
    - ROE 已在评分里，不再另设权益增速偏离罚；
    - 红线缺口的阈值直接取 scoring_v143_data 的第一段上界，评分 0 分时同步重罚；
    - EVE 不进入日常梯度，只有超过 eve_pass_threshold 才加固定重罚。

    score_sink（可选 dict）：每次评估把真实 0-500 评分写入
    score_sink["last"] / score_sink["best"]，供进度回调展示“当前这次评分”。
    targets 保留在签名里但**不进入 obj**：评分规则固定，targets 只在
    engines._enrich_best 里用于生成 target_gap / suggestions 对照展示。
    """
    opts = options or {}
    dyn_keys = dyn_keys if dyn_keys is not None else [it["key"] for it in DYNAMIC_ITEMS]
    fixed_map = fixed_map or {}
    # 轻量缓存：同一次粗筛/精修里重复评估同一 x 时复用目标值、评分和 trace 摘要。
    # trace 摘要只保留展示字段，不缓存完整矩阵，避免候选种群带来内存膨胀。
    obj_cache = {}

    def obj(x):
        key = tuple(np.round(np.asarray(x, dtype=float), 8).tolist())
        if key in obj_cache:
            objective, score, _trace = obj_cache[key]
            if score_sink is not None:
                score_sink["last"] = score
                score_sink["last_obj"] = objective
            return objective
        full, shape = _decode_x(x, dyn_keys, fixed_map, opts)
        ev = evaluate_plan(base_bs, full, targets, _opts_with_shape(opts, shape))
        ind = ev["ind"]
        score = ev["score"]
        objective = _search_objective(ind, score, opts, ev.get("detail"))
        obj_cache[key] = (float(objective), float(score), _trace_summary(ev))
        if score_sink is not None:
            score_sink["last"] = score
            score_sink["last_obj"] = objective
            # “当前最优”按与 DE/SLSQP 相同的目标函数判定，不再按裸 score。
            if score_sink.get("best_obj") is None or objective < score_sink["best_obj"]:
                score_sink["best_obj"] = objective
                score_sink["best"] = score
                score_sink["best_score"] = score
        return objective
    obj.cache = obj_cache
    return obj



def _merged(base, override):
    out = dict(base)
    out.update(override or {})
    return out


def _bounds(dyn_keys):
    kmap = {it["key"]: it["bound"] for it in DYNAMIC_ITEMS}
    kmap.update({it["key"]: it["bound"] for it in MONTHLY_SHAPE_ITEMS})
    return [kmap[k] for k in dyn_keys]


def _rank_by_search_objective(pop, base_bs, targets, opts, dyn_keys, fixed_map, top_n,
                              obj_cache=None):
    """按与 make_objective 完全相同的目标函数给粗筛种群排序，取 Top-N。

    方案 A：搜索目标和最终择优不再分叉。排序键统一为
    obj = (500 - 真实评分) × 评分优先系数 + 红线/EVE 罚；日志同时打印真实评分，便于核对。
    obj_cache：make_objective 的轻量缓存，命中时不再重复跑现金流/五大引擎。
    """
    scored = []
    for row in pop:
        key = tuple(np.round(np.asarray(row, dtype=float), 8).tolist())
        if obj_cache is not None and key in obj_cache:
            objective, score, _trace = obj_cache[key]
        else:
            full, shape = _decode_x(np.asarray(row, dtype=float), dyn_keys, fixed_map, opts)
            ev = evaluate_plan(base_bs, full, targets, _opts_with_shape(opts, shape))
            objective = float(_search_objective(ev["ind"], ev["score"], opts, ev.get("detail")))
            score = float(ev["score"])
            if obj_cache is not None:
                obj_cache[key] = (objective, score, _trace_summary(ev))
        scored.append((float(objective), float(score), row))

    scored.sort(key=lambda t: t[0])
    picked = [np.asarray(row, dtype=float) for _, _, row in scored[:max(1, int(top_n))]]
    logger.info("粗筛 Top-%d 目标函数：%s（对应真实评分：%s）",
                len(picked),
                [round(float(o), 2) for o, _, _ in scored[:max(1, int(top_n))]],
                [round(float(s), 2) for _, s, _ in scored[:max(1, int(top_n))]])
    return np.array(picked, dtype=float)


# ------------------------------------------------------------
# 轨迹方案公共构造：统一 ACOR/DE/jSO/SLSQP 的 plan_table 口径
# ------------------------------------------------------------
def _trace_plan_payload(base_bs, full, ev):
    """把一次完整评估转成 trace 展示用的方案（评分/摆布表/指标/明细）。"""
    plan_table = ev.get("plan_table") or []
    if not plan_table:
        plan = build_plan(base_bs, full)
        plan_table = [{"name": DYNAMIC_ITEMS[i]["name"], "side": DYNAMIC_ITEMS[i]["side"],
                       "ratio": round(float(full[i]), 4),
                       "scale": round(float(plan.get(DYNAMIC_ITEMS[i]["key"], 0)), 1)}
                      for i in range(min(len(DYNAMIC_ITEMS), len(full)))]
    return {
        "score": round(float(ev["score"]), 2),
        "grade": ev["grade"],
        "plan_table": _fmt_engine(plan_table),
        "indicators": _fmt_ind(ev["ind"]),
        "detail": _fmt_detail(ev["detail"]),
        "engine": _fmt_engine(ev["engine"]),
    }


# ------------------------------------------------------------
# 1. ACOR 连续蚁群粗筛
# ------------------------------------------------------------
def _sensitivity_guided_point(obj, ndim, lo, hi):
    """一阶灵敏度热启动：从基准解出发逐维试探有利方向，合成一个引导点。
    让蚁群初始采样中心就偏向目标方向，而不是全空间盲采。"""
    base = np.ones(ndim)
    f0 = obj(base)
    step = 0.03
    guided = base.copy()
    span = (hi - lo)
    for d in range(ndim):
        improved = False
        for sgn in (1, -1):
            trial = base.copy()
            trial[d] = np.clip(base[d] + sgn * step, lo[d], hi[d])
            if obj(trial) < f0:  # 该方向让得分更高（obj 更小）
                guided[d] = np.clip(base[d] + sgn * span[d] * 0.15, lo[d], hi[d])
                improved = True
                break
    return np.clip(guided, lo, hi)


def acor_rough_screen(base_bs, targets, options=None, progress_cb=None):
    opts = options or {}
    dyn_keys, fixed_map, _ = _resolve_decision_vars(opts)
    p = _merged(ACOR_P, opts.get("acor"))
    top_n = _merged(SLSQP_P, opts.get("slsqp"))["top_n"]
    score_sink = {"last": None, "last_obj": None, "best": None,
                  "best_obj": None, "best_score": None}
    obj = make_objective(base_bs, targets, opts, dyn_keys, fixed_map,
                         score_sink=score_sink)
    ndim = len(dyn_keys)
    lo = np.array([b[0] for b in _bounds(dyn_keys)])
    hi = np.array([b[1] for b in _bounds(dyn_keys)])

    def _pc(pct, msg):
        if progress_cb:
            progress_cb("algorithm", pct, msg)

    # --- 20261029 进度细化：粗筛内部 40→52 按"已评估次数/总评估次数"细分 ---
    # 总评估 = 灵敏度引导(基准1 + 逐维双向试探 2×ndim) + 初始档案(k)
    #         + 迭代(m×max_iter 蚂蚁 + 每代1次 trace 完整评估)
    n_warm = 1 + 2 * ndim if p.get("warm_start", 1) else 0
    n_total = n_warm + p["k"] + p["m"] * p["max_iter"] + p["max_iter"]
    n_done = {"n": 0}

    def _counted_obj(x):
        n_done["n"] += 1
        r = obj(x)
        _pc(40 + int(12 * n_done["n"] / n_total),
            f"🐜 ACOR 蚁群粗筛：第 {n_done['n']}/{n_total} 次，"
            f"当前评分 {round(float(score_sink['last']), 1)}"
            f"（obj {round(float(score_sink['last_obj']), 1)}）")
        return r

    # --- 提效① 灵敏度热启动：初始档案 = 基准解 + 引导点 + 随机 ---
    seeds = [np.ones(ndim)]
    if p.get("warm_start", 1):
        seeds.append(_sensitivity_guided_point(_counted_obj, ndim, lo, hi))
    n_rand = p["k"] - len(seeds)
    if n_rand > 0:
        seeds.append(lo + np.random.random((n_rand, ndim)) * (hi - lo))
    archive = np.vstack(seeds)
    fitness = np.array([_counted_obj(s) for s in archive])
    order = np.argsort(fitness)
    archive, fitness = archive[order], fitness[order]

    weights = (1.0 / p["q"]) * np.exp(-np.arange(p["k"]) / p["q"])
    weights /= weights.sum()

    tol = float(p.get("early_stop_tol", 0.01))  # 连续适应度：提升 0.01 就算有改进
    patience = int(p.get("patience", 8))
    no_improve = 0
    best_prev = float(fitness.min())

    trace = []
    for it in range(p["max_iter"]):
        # 进度更新：按已评估比例细分（counted_obj 已实时推进）；这里补轮次+最优评分
        _pc(40 + int(12 * n_done["n"] / n_total),
            f"🐜 ACOR 蚁群粗筛：第 {it+1}/{p['max_iter']} 轮"
            f"（已评估 {n_done['n']}/{n_total} 次，当前最优评分 "
            f"{round(float(score_sink['best']), 1)}，obj {round(float(score_sink['best_obj']), 1)}）")
        # --- 提效② ξ 自适应衰减：前期探索、后期围绕精英集中 ---
        decay = 0.7 * it / p["max_iter"] if p.get("xi_decay", 1) else 0.0
        xi_eff = p["xi"] * (1 - decay)

        new = np.zeros((p["m"], ndim))
        for a in range(p["m"]):
            center = archive[np.random.choice(p["k"], p=weights)]
            dist = np.abs(archive - center).mean(axis=0)
            sigma = np.maximum(xi_eff * dist, 1e-3)
            new[a] = np.clip(np.random.normal(center, sigma), lo, hi)

        # 代内 m 只蚂蚁串行评估：本任务为 CPU 密集，CPython GIL 下线程池是
        # 假并行（同一时刻仅一个线程执行），还叠加锁竞争与重复建 session，实测
        # 比串行更慢，故直接串行。
        new_fit = np.array([_counted_obj(s) for s in new])

        cand = np.vstack([archive, new])
        cand_fit = np.concatenate([fitness, new_fit])
        order = np.argsort(cand_fit)
        archive = cand[order][: p["k"]]
        fitness = cand_fit[order][: p["k"]]

        # --- 提效⑤ 早停：连续 patience 代提升 < tol 即停 ---
        cur_best = float(fitness.min())
        if best_prev - cur_best < tol:
            no_improve += 1
        else:
            no_improve = 0
        best_prev = cur_best
        if patience > 0 and no_improve >= patience:
            break
        # 记录本代优化轨迹（展示用）：直接复用 make_objective 已缓存的评估，避免重复跑完整管线。
        best_idx = np.argsort(fitness)[0]
        best_ev, best_full = _trace_from_cache(
            obj.cache, archive[best_idx], base_bs, targets, opts, dyn_keys, fixed_map)
        if best_full is None:
            best_full, _shape = _decode_x(archive[best_idx], dyn_keys, fixed_map, opts)
        best_plan = _trace_plan_payload(base_bs, best_full, best_ev)
        best_plan["obj"] = round(float(_search_objective(best_ev["ind"], best_ev["score"], opts, best_ev.get("detail"))), 2)
        trace.append({
            "algo": "ACOR",
            "iter": it + 1,
            "obj": best_plan["obj"],
            "best": best_plan["score"],
            "top3": [best_plan["score"]],
            "top3_plans": [best_plan],
        })

    return _rank_by_search_objective(archive, base_bs, targets, opts,
                                 dyn_keys, fixed_map, top_n, obj_cache=obj.cache), trace


# ------------------------------------------------------------
# 2. DE 差分进化粗筛
# ------------------------------------------------------------
def de_rough_screen(base_bs, targets, options=None, progress_cb=None):
    opts = options or {}
    dyn_keys, fixed_map, _ = _resolve_decision_vars(opts)
    p = _merged(DE_P, opts.get("de"))
    # scipy 的 differential_evolution 要求种群规模 >= 5，否则直接抛 ValueError；
    # 决策中心若把 np 配得比 5 小，这里自动抬到下限，避免整个任务失败。
    if int(p["np"]) < 5:
        print(f"[de] 种群 np={p['np']} 小于 scipy 下限 5，已自动调整为 5")
        p["np"] = 5
    top_n = _merged(SLSQP_P, opts.get("slsqp"))["top_n"]
    obj = make_objective(base_bs, targets, opts, dyn_keys, fixed_map)
    ndim = len(dyn_keys)
    init = np.vstack([np.ones(ndim),
                      np.random.uniform([b[0] for b in _bounds(dyn_keys)],
                                        [b[1] for b in _bounds(dyn_keys)],
                                        size=(p["np"] - 1, ndim))])
    # 逐代回调：记录每代最优方案（含五大引擎结果+评分明细，供决策中心展示）
    de_trace = []

    def _cb(xk, convergence):
        full, _shape_k = _decode_x(np.asarray(xk, dtype=float), dyn_keys, fixed_map, opts)
        ev, _unused_full = _trace_from_cache(
            obj.cache, np.asarray(xk, dtype=float), base_bs, targets, opts, dyn_keys, fixed_map)
        best_plan = _trace_plan_payload(base_bs, full, ev)
        best_plan["obj"] = round(float(_search_objective(ev["ind"], ev["score"], opts, ev.get("detail"))), 2)
        de_trace.append({
            "algo": "DE", "iter": len(de_trace) + 1,
            "obj": best_plan["obj"],
            "best": best_plan["score"],
            "top3": [best_plan["score"]],
            "top3_plans": [best_plan],
        })
        # 进度更新：DE 第 N / max_iter 轮
        if progress_cb:
            it = len(de_trace)
            progress_cb("algorithm", 65 + int(it / p["max_iter"] * 10),
                        f"🧬 DE 差分进化粗筛：第 {it}/{p['max_iter']} 轮，"
                        f"当前最优评分 {round(float(ev['score']), 1)}"
                        f"（obj {round(float(best_plan['obj']), 1)}）")
        return False  # 不提前终止，让 max_iter 跑满（全局搜索）

    result = differential_evolution(
        obj,
        bounds=_bounds(dyn_keys),
        init=init,
        maxiter=p["max_iter"],
        popsize=1,
        mutation=(p["f"], p["f"]),
        recombination=p["cr"],
        seed=42,
        polish=False,
        tol=float(p.get("tol", 1e-6)),  # 收敛容差调小 → 与 ACOR 一样逐代跑满 max_iter，避免过早收敛
        callback=_cb,
    )
    try:
        pop = result.population
    except (AttributeError, KeyError):
        # 兼容旧版 scipy：无 population 属性时，用最优解 + 随机扰动补足
        print("[de] 当前 scipy 无 result.population，回退用最优解+扰动")
        x_best = np.asarray(result.x, dtype=float)
        extra = np.random.uniform([b[0] for b in _bounds(dyn_keys)],
                                  [b[1] for b in _bounds(dyn_keys)],
                                  size=(max(0, p["np"] - 1), ndim))
        pop = np.vstack([x_best, extra])
    return _rank_by_search_objective(pop, base_bs, targets, opts,
                                 dyn_keys, fixed_map, top_n, obj_cache=obj.cache), de_trace


# ------------------------------------------------------------
# 2.5 jSO 全局搜索（L-SHADE 变体）
# ------------------------------------------------------------
def jso_rough_screen(base_bs, targets, options=None, progress_cb=None, seed_starts=None):
    """jSO 粗筛：ACOR Top 解热启动 + current-to-pbest/1 + 自适应 F/CR + 外部存档。

    参数（options.jso）：
      np / max_eval / max_iter / p / h / archive_rate / f0 / cr0 /
      min_np / warm_start / seed / use_archive
    返回 (top_n 个动态维解, 每代 trace)。
    """
    opts = options or {}
    dyn_keys, fixed_map, _ = _resolve_decision_vars(opts)
    p = _merged(JSO_P, opts.get("jso"))
    top_n = _merged(SLSQP_P, opts.get("slsqp"))["top_n"]

    max_eval = max(4, int(p["max_eval"]))
    max_iter = max(1, int(p["max_iter"]))
    np0 = max(4, min(int(p["np"]), max_eval))
    min_np = max(4, min(int(p["min_np"]), np0))
    pbest_ratio = min(0.5, max(0.05, float(p["p"])))
    H = max(2, int(p["h"]))
    archive_rate = max(0.0, float(p["archive_rate"]))
    use_archive = bool(int(p.get("use_archive", 1)))
    warm_start = bool(int(p.get("warm_start", 1)))
    seed = int(p.get("seed", 42))
    rng = np.random.RandomState(seed)

    ndim = len(dyn_keys)
    lo = np.array([b[0] for b in _bounds(dyn_keys)])
    hi = np.array([b[1] for b in _bounds(dyn_keys)])
    score_sink = {"last": None, "last_obj": None, "best": None,
                  "best_obj": None, "best_score": None}
    obj = make_objective(base_bs, targets, opts, dyn_keys, fixed_map,
                         score_sink=score_sink)

    def _pc(pct, msg):
        if progress_cb:
            progress_cb("algorithm", pct, msg)

    # ---- 初始化：ACOR Top 解 + 随机补足 ----
    pop = []
    if warm_start and seed_starts is not None:
        for row in list(seed_starts)[:np0]:
            pop.append(np.clip(np.asarray(row, dtype=float), lo, hi))
    while len(pop) < np0:
        pop.append(lo + rng.random(ndim) * (hi - lo))
    pop = [np.asarray(x, dtype=float).copy() for x in pop[:np0]]

    n_eval = 0
    fitness = []
    for x in pop:
        if n_eval >= max_eval:
            break
        fitness.append(float(obj(x)))
        n_eval += 1
    if not fitness:
        fitness = [float(obj(pop[0]))]
        n_eval = 1
    pop = pop[:len(fitness)]
    fitness = np.asarray(fitness, dtype=float)

    # ---- 自适应 F/CR 历史 + 外部存档 ----
    m_f = np.full(H, float(p["f0"]))
    m_cr = np.full(H, float(p["cr0"]))
    archive = []
    trace = []
    best_idx = int(np.argmin(fitness))

    logger.info("jSO 粗筛开始：ndim=%d np=%d max_eval=%d p=%.2f H=%d",
                ndim, len(pop), max_eval, pbest_ratio, H)
    _pc(66, f"🧬 jSO 全局搜索启动（NP={len(pop)}，预算 {max_eval} 次评估）")

    for gen in range(max_iter):
        if n_eval >= max_eval:
            break

        # jSO 种群随评估进度线性收缩：NP0 → min_np
        denom = max(1, max_eval - np0)
        progress = (max_eval - n_eval) / denom
        cur_np = int(round(np0 * progress))
        cur_np = max(min_np, min(np0, cur_np))
        cur_np = min(cur_np, len(pop))

        order = np.argsort(fitness)
        pop = [pop[i] for i in order[:cur_np]]
        fitness = fitness[order[:cur_np]]
        if len(pop) < 2:
            break
        order = np.argsort(fitness)

        n_pbest = max(2, int(math.ceil(pbest_ratio * cur_np)))
        n_pbest = min(n_pbest, cur_np)
        success_f, success_cr, success_delta = [], [], []

        for i in range(cur_np):
            if n_eval >= max_eval:
                break

            r = rng.randint(H)
            F = m_f[r] + 0.1 * rng.randn()
            if F <= 0:
                F = 0.1
            elif F > 1:
                F = 1.0
            CR = m_cr[r] + 0.1 * rng.randn()
            CR = min(1.0, max(0.0, CR))

            # current-to-pbest/1：pbest 从前 p 比例个体里选
            pbest_pool = order[:n_pbest]
            pbest_idx = int(rng.choice(pbest_pool))
            if pbest_idx == i and cur_np > 1:
                pbest_idx = int(pbest_pool[(list(pbest_pool).index(pbest_idx) + 1) % len(pbest_pool)])

            r1 = rng.randint(cur_np)
            while r1 == i:
                r1 = rng.randint(cur_np)

            # r2 从种群 + 外部存档里选，且与 i/r1 不同
            pool = pop + archive
            r2 = rng.randint(len(pool))
            while r2 == i or r2 == r1:
                r2 = rng.randint(len(pool))
            base2 = pool[r2]

            mutant = pop[i] + F * (pop[pbest_idx] - pop[i]) + F * (pop[r1] - base2)
            mutant = np.clip(mutant, lo, hi)

            trial = pop[i].copy()
            jrand = rng.randint(ndim)
            for j in range(ndim):
                if rng.rand() < CR or j == jrand:
                    trial[j] = mutant[j]

            f_trial = float(obj(trial))
            n_eval += 1
            if f_trial < fitness[i]:
                if use_archive:
                    archive.append(pop[i].copy())
                    max_archive = max(1, int(archive_rate * np0))
                    if len(archive) > max_archive:
                        archive = archive[-max_archive:]
                success_f.append(F)
                success_cr.append(CR)
                success_delta.append(float(fitness[i] - f_trial))
                pop[i] = trial
                fitness[i] = f_trial

        # SHADE 加权 Lehmer 均值更新 F/CR 记忆
        if success_delta:
            w = np.asarray(success_delta, dtype=float)
            w = w / w.sum()
            sf = np.asarray(success_f, dtype=float)
            scr = np.asarray(success_cr, dtype=float)
            slot = gen % H
            denom_f = float(np.sum(w * sf))
            if denom_f > 0:
                m_f[slot] = float(np.sum(w * sf * sf) / denom_f)
            m_cr[slot] = float(np.sum(w * scr))

        # ---- 本代最优方案：直接复用 make_objective 缓存，供前端展示 ----
        best_idx = int(np.argmin(fitness))
        best_ev, best_full = _trace_from_cache(
            obj.cache, pop[best_idx], base_bs, targets, opts, dyn_keys, fixed_map)
        if best_full is None:
            best_full, _shape = _decode_x(pop[best_idx], dyn_keys, fixed_map, opts)
        best_plan = _trace_plan_payload(base_bs, best_full, best_ev)
        best_plan["obj"] = round(float(_search_objective(best_ev["ind"], best_ev["score"], opts, best_ev.get("detail"))), 2)
        trace.append({
            "algo": "JSO", "iter": gen + 1,
            "obj": best_plan["obj"],
            "best": best_plan["score"],
            "top3": [best_plan["score"]],
            "top3_plans": [best_plan],
            "n_eval": n_eval,
            "np": cur_np,
        })
        logger.info("jSO 第 %d 代：NP=%d 已评估=%d 当前最优=%s",
                    gen + 1, cur_np, n_eval, best_plan["score"])
        _pc(66 + int(14 * min(1.0, n_eval / max_eval)),
            f"🧬 jSO 全局搜索：第 {gen+1} 代，NP={cur_np}，"
            f"已评估 {n_eval}/{max_eval}，当前最优评分 {best_plan['score']}"
            f"（obj {best_plan['obj']}）")

    starts = _rank_by_search_objective(np.array(pop, dtype=float),
                                   base_bs, targets, opts, dyn_keys, fixed_map, top_n,
                                   obj_cache=obj.cache)
    logger.info("jSO 粗筛完成：评估=%d 代=%d 返回 Top-%d", n_eval, len(trace), len(starts))
    return starts, trace


# ------------------------------------------------------------
# 3. SLSQP 非线性规划精修
# ------------------------------------------------------------
def slsqp_refine(base_bs, targets, starts, options=None, progress_cb=None,
                 stage_pct_start=80, source_tags=None, return_trace=False):
    opts = options or {}
    dyn_keys, fixed_map, _ = _resolve_decision_vars(opts)
    p = _merged(SLSQP_P, opts.get("slsqp"))
    obj = make_objective(base_bs, targets, opts, dyn_keys, fixed_map)
    refined = []
    trace = []
    n_starts = len(starts)
    for i, x0 in enumerate(starts):
        x0 = np.asarray(x0, dtype=float)
        full0, shape0 = _decode_x(x0, dyn_keys, fixed_map, opts)
        ev0 = evaluate_plan(base_bs, full0, targets, _opts_with_shape(opts, shape0))
        start_plan = _trace_plan_payload(base_bs, full0, ev0)
        obj0 = _search_objective(ev0["ind"], ev0["score"], opts, ev0.get("detail"))
        start_plan["obj"] = round(float(obj0), 2)

        if int(p.get("max_iter", 1)) <= 0:
            xr = x0.copy()
            ev1, refined_plan = ev0, start_plan
            obj1 = obj0
            accepted = True
        else:
            res = minimize(
                obj, x0, method="SLSQP", bounds=_bounds(dyn_keys),
                options={"maxiter": p["max_iter"], "ftol": p["ftol"]},
            )
            xr = np.clip(res.x, [b[0] for b in _bounds(dyn_keys)],
                         [b[1] for b in _bounds(dyn_keys)])
            full1, shape1 = _decode_x(xr, dyn_keys, fixed_map, opts)
            ev1 = evaluate_plan(base_bs, full1, targets, _opts_with_shape(opts, shape1))
            refined_plan = _trace_plan_payload(base_bs, full1, ev1)
            obj1 = _search_objective(ev1["ind"], ev1["score"], opts, ev1.get("detail"))
            refined_plan["obj"] = round(float(obj1), 2)
            # 只采用不比粗筛起点差的精修解；按同一目标函数比较，避免“分数升但红线恶化”
            accepted = float(obj1) <= float(obj0)

        x_final = xr if accepted else x0.copy()
        final_ev = ev1 if accepted else ev0
        final_plan = refined_plan if accepted else start_plan
        refined.append(x_final)
        src = source_tags[i] if source_tags and i < len(source_tags) else "unknown"
        trace.append({
            "algo": "SLSQP",
            "iter": i + 1,
            "source": src,
            "start_score": round(float(ev0["score"]), 2),
            "refined_score": round(float(ev1["score"]), 2),
            "final_score": round(float(final_ev["score"]), 2),
            "start_obj": round(float(obj0), 2),
            "refined_obj": round(float(obj1), 2),
            "objective_gain": round(float(obj0) - float(obj1), 2),
            "score_gain": round(float(ev1["score"]) - float(ev0["score"]), 2),
            "accepted": bool(accepted),
            "refined": bool(int(p.get("max_iter", 1)) > 0),   # 是否真的执行了 SLSQP（max_iter=0 时为 false）
            "x0": [round(float(v), 4) for v in x0],
            "x": [round(float(v), 4) for v in x_final],
            "start_plan": start_plan,
            "refined_plan": refined_plan,
            "final_plan": final_plan,
            # 内部完整结果：供 run_algorithm_engine 复用，返回 API 前会移除，不进入响应。
            "_result": final_ev,
        })

        # 进度更新：SLSQP 第 i+1 / n_starts 个起点 + 精修前后评分
        if progress_cb:
            progress_cb("algorithm",
                        stage_pct_start + int((i + 1) / max(1, n_starts) * 10),
                        f"🎯 SLSQP 精修：第 {i+1}/{n_starts} 个起点（{src}）"
                        f"，{trace[-1]['start_score']} → {trace[-1]['refined_score']} 分"
                        f"（obj {trace[-1]['start_obj']} → {trace[-1]['refined_obj']}）"
                        f"，{('采用精修解' if accepted else '保留原解') if trace[-1]['refined'] else '未执行精修（保留起点）'}")
    if return_trace:
        return np.array(refined), trace
    return np.array(refined)


# ------------------------------------------------------------
# 4. 算法引擎总入口（算法优先）
# ------------------------------------------------------------
def run_algorithm_engine(base_bs, targets, options=None, progress_cb=None):
    """算法引擎：ACOR / DE / jSO 三路粗筛 → 合并 Top 起点 → 共用一次 SLSQP。

    每个候选为 (x, ind, score, detail, grade, source)。
    返回 (scored, trace, slsqp_trace)；不再生成 pipeline/stages 展示数据。
    """
    opts = options or {}
    n_candidates = opts.get("n_candidates", 6)
    engines_cfg = opts.get("engines", {})

    def _cb(pct, msg):
        if progress_cb:
            progress_cb("algorithm", pct, msg)

    dyn_keys, fixed_map, dv_err = _resolve_decision_vars(opts)
    if dv_err:
        raise ValueError(dv_err)

    trace = []
    source_arrays = []   # [(source, starts), ...]

    # ---- 阶段1：ACOR 蚁群粗筛 ----
    _cb(40, "算法引擎：ACOR 蚁群粗筛启动")
    acor_starts, acor_trace = acor_rough_screen(
        base_bs, targets, opts,
        progress_cb=lambda stage, pct, msg: _cb(pct, msg))
    for t in acor_trace:
        t["algo"] = "ACOR"
    trace.extend(acor_trace)
    source_arrays.append(("acor", acor_starts))
    logger.info("ACOR 粗筛完成：返回 %d 个起点，%d 代轨迹", len(acor_starts), len(acor_trace))

    # ---- 阶段2：DE 差分进化粗筛（engines.de=False 时跳过） ----
    if engines_cfg.get("de", True):
        _cb(55, "算法引擎：DE 差分进化粗筛启动")
        de_starts, de_trace = de_rough_screen(
            base_bs, targets, opts,
            progress_cb=lambda stage, pct, msg: _cb(pct, msg))
        trace.extend(de_trace)
        source_arrays.append(("de", de_starts))
        logger.info("DE 粗筛完成：返回 %d 个起点，%d 代轨迹", len(de_starts), len(de_trace))
    else:
        _cb(55, "算法引擎：DE 已关闭，跳过差分粗筛")

    # ---- 阶段3：jSO 全局搜索（ACOR Top 解热启动） ----
    if engines_cfg.get("jso", True):
        _cb(66, "算法引擎：jSO 全局搜索启动")
        jso_starts, jso_trace = jso_rough_screen(
            base_bs, targets, opts,
            progress_cb=lambda stage, pct, msg: _cb(pct, msg),
            seed_starts=acor_starts)
        trace.extend(jso_trace)
        source_arrays.append(("jso", jso_starts))
        logger.info("jSO 粗筛完成：返回 %d 个起点，%d 代轨迹", len(jso_starts), len(jso_trace))
    else:
        _cb(66, "算法引擎：jSO 已关闭，跳过全局搜索")

    # ---- 阶段4：三源合并，共用一次 SLSQP ----
    slsqp_param = _merged(SLSQP_P, opts.get("slsqp"))
    top_n = max(1, int(slsqp_param["top_n"]))
    selected, selected_src = [], []
    max_len = max((len(arr) for _, arr in source_arrays), default=0)
    for rank in range(max_len):
        for src, arr in source_arrays:
            if len(selected) >= top_n:
                break
            if rank < len(arr):
                selected.append(arr[rank])
                selected_src.append(src)
        if len(selected) >= top_n:
            break
    if not selected:
        raise ValueError("三个粗筛来源都没有返回候选，无法进入 SLSQP")

    _cb(80, "算法引擎：三源粗筛完成 → SLSQP 共用精修")
    slsqp_refined, slsqp_trace = slsqp_refine(
        base_bs, targets, selected, opts,
        progress_cb=lambda stage, pct, msg: _cb(pct, msg),
        stage_pct_start=80, source_tags=selected_src, return_trace=True)

    # ---- 阶段5：统一评分择优（直接复用 SLSQP 的 final_plan，不再重跑评估） ----
    _cb(92, "算法引擎：统一评分（红线过滤 + 四指标加权）")
    scored = []
    for item in slsqp_trace:
        final_ev = item.pop("_result", None)
        final_plan = item.get("final_plan") or {}
        if final_ev is None:
            # 兼容外部直接调用 slsqp_refine 的旧路径：只在缺失时补一次完整评估。
            full, _shape = _decode_x(np.asarray(item["x"], dtype=float), dyn_keys, fixed_map, opts)
            final_ev = evaluate_plan(base_bs, full, targets, _opts_with_shape(opts, _shape))
        ind = final_ev.get("indicators") or final_plan.get("indicators") or {}
        score = float(final_ev.get("score", final_plan.get("score", 0.0)))
        detail = final_ev.get("detail") or final_plan.get("detail") or {}
        grade = final_ev.get("grade", final_plan.get("grade", "D"))
        if detail.get("red_line", False):
            continue
        full, _ = _decode_x(np.asarray(item["x"], dtype=float), dyn_keys, fixed_map, opts)
        objective = _search_objective(ind, score, opts, detail)
        scored.append((float(objective), full.tolist(), ind, score,
                       detail, grade, item.get("source", "unknown"), final_ev))
    scored.sort(key=lambda r: r[0])
    logger.info("算法引擎完成：候选=%d 冠军评分=%s 来源=%s 目标函数=%s",
                len(scored), round(float(scored[0][3]), 2) if scored else None,
                scored[0][6] if scored else None,
                round(float(scored[0][0]), 2) if scored else None)
    return [row[1:] for row in scored[:n_candidates]], trace, slsqp_trace
