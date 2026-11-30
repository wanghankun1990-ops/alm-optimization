# -*- coding: utf-8 -*-
"""
src/engines.py — 算法引擎协调（真实公式版 v20261008）

算法编排：ACOR 蚁群 + DE 差分进化 + jSO 全局搜索粗筛 → 合并候选共用一次 SLSQP 精修 → 统一评分择优。
响应只保留 best / best_dl 与 trace / slsqp_trace；候选只在内部排序使用，不再返回 pipeline / candidates。
  engine.inputs   算法 12 条月度动作摘要（M1..M12；BMD 为空数组）
  engine.outputs  五大引擎按真实监管公式计算的中间量明细（CAR/LCR/NSFR/NIM/EVE/ROE）
"""
import logging

from src.algorithms import run_algorithm_engine, _search_objective
from src.common_bmd.service import _assert_engine_contract
from src.config import TARGET_DEFAULTS, EVE_PASS_THRESHOLD
from src.indicators import build_plan

# 启动时校验 65 桶与 engine_params_real.json 与引擎唯一来源一致
_assert_engine_contract()

SUPPORTED_MODES = ("algorithm", "acor", "dl")  # algorithm=双引擎(ACOR+DE+jSO 粗筛+SLSQP+路线B)；acor=单算法(ACOR+DE+jSO 粗筛+SLSQP)；dl=MM策略推理

logger = logging.getLogger(__name__)


def validate_targets(targets):
    """目标合理性校验（决策中心前置校验，不通过直接拒绝提交）。
    目标=ROE/CAR/LCR/NSFR/EVE；NIM 为可选目标，未传则跳过校验；净利润/总资产兼容字段不再参与校验。"""
    errors = []
    car_target = targets.get("car", 0.13)
    nim_target = targets.get("nim")

    if car_target < 0.11:
        errors.append(f"CAR 目标 {car_target:.2%} 低于 11.0% 监管下限")
    if car_target > 0.16:
        errors.append(f"CAR 目标 {car_target:.2%} 超出可测算上限 16%")
    if nim_target is not None and not (0.008 <= nim_target <= 0.05):
        errors.append(f"NIM 目标 {nim_target:.2%} 需在 0.8%~5.0%")

    # ---- 监管目标（决策中心截图 REG_ 编码）----
    roe_target = targets.get("roe", 0.12)
    eve_target = targets.get("eve", 0.6)
    nsfr_target = targets.get("nsfr", 1.052)
    lcr_target = targets.get("lcr", 1.46)
    if not (0.0 < roe_target <= 0.25):
        errors.append(f"ROE 目标 {roe_target:.2%} 需在 (0, 25%]")
    if not (0.0 < eve_target <= 1.0):
        errors.append(f"EVE 目标 {eve_target:.2%} 需在 (0, 100%]")
    if not (0.85 <= nsfr_target <= 1.50):
        errors.append(f"NSFR 目标 {nsfr_target:.2%} 需在 85%~150%")
    if not (1.00 <= lcr_target <= 1.80):
        errors.append(f"LCR 目标 {lcr_target:.2%} 需在 100%~180%")
    return (len(errors) == 0), errors


def risk_hints(ind):
    """风险提示（规则引擎，未触红线但接近预警线）。"""
    hints = []
    if ind.get("lcr", 0) < 1.30:
        hints.append(f"LCR={ind['lcr']:.1%}，接近/低于 130% 安全线")
    if ind.get("nsfr", 0) < 1.10:
        hints.append(f"NSFR={ind['nsfr']:.1%}，接近/低于 110% 安全线")
    if ind.get("car", 0) < 0.12:
        hints.append(f"CAR={ind['car']:.2%}，接近/低于 12% 安全线")
    if ind.get("interbank_ratio", 0) > 0.30:
        hints.append(f"同业负债占比={ind['interbank_ratio']:.1%}，接近 33.33% 上限")
    if ind.get("ldr", 0) > 1.0:
        hints.append(f"存贷比={ind['ldr']:.1%}，高于 100% 常规水平")
    # EVE 用百分数口径，通过线取 config.EVE_PASS_THRESHOLD（默认 60%，与 targets.eve 对齐）
    eve = ind.get("eve") or 0.0
    eve_line = EVE_PASS_THRESHOLD * 100.0
    if eve > eve_line:
        hints.append(f"EVE 利率冲击损失/权益={eve:.1f}%，已超通过线 {eve_line:.0f}%（obj 固定重罚）")
    elif eve > eve_line * 0.9:
        hints.append(f"EVE 利率冲击损失/权益={eve:.1f}%，逼近通过线 {eve_line:.0f}%")
    return hints or ["未触发明显风险预警"]


# 目标对照口径（20261130）：六指标全部归一成小数比例后比较，展示时再 ×100 成百分数。
#   · car / roe / lcr / nsfr / nim：指标本身就是小数比例，直接比；
#   · eve：指标是“ΔEVE/Tier1 百分数”（如 54.7），目标按小数给（0.60=60%），比较前 /100；
#   · 方向：EVE 越低越好（≤ 目标），其余五项越高越好（≥ 目标）。
_TARGET_SPEC = (
    ("car",  "CAR",  "ge"),
    ("nim",  "NIM",  "ge"),
    ("roe",  "ROE",  "ge"),
    ("lcr",  "LCR",  "ge"),
    ("nsfr", "NSFR", "ge"),
    ("eve",  "EVE",  "le"),
)


def target_gap(ind, targets):
    """目标 vs 实际的对照结果（只对照，不参与评分/排序）。

    返回 {kpi: {label, target, actual, gap, dir, pass}}：
      · gap = actual − target（小数口径，正数=超出目标）；
      · dir 为 "ge" 表示越高越好、"le" 表示越低越好；
      · 目标未传（None）或指标缺失时该项不出现在结果里。
    """
    out = {}
    if not isinstance(ind, dict):
        return out
    tg = targets or {}
    for key, label, direction in _TARGET_SPEC:
        tgt = tg.get(key)
        act = ind.get(key)
        if tgt is None or act is None:
            continue
        try:
            tgt = float(tgt)
            act = float(act)
        except (TypeError, ValueError):
            continue
        if key == "eve":
            act = act / 100.0
        gap = act - tgt
        ok = gap >= -1e-9 if direction == "ge" else gap <= 1e-9
        out[key] = {
            "label": label,
            "target": round(tgt, 6),
            "actual": round(act, 6),
            "gap": round(gap, 6),
            "dir": direction,
            "pass": bool(ok),
        }
    return out


def suggestions(ind, targets):
    """调整建议（规则引擎，基于指标与目标差距）。

    20261130：六项目标全部读 targets（原来是 CAR/NIM 读目标、LCR/NSFR/ROE 写死阈值，
    导致客户改目标时一半生效一半不生效）；目标未传时回落到 TARGET_DEFAULTS。
    """
    tg = {k: (targets or {}).get(k) for k in ("car", "nim", "roe", "lcr", "nsfr", "eve")}
    sugs = []
    if (ind.get("car") or 0.0) < (tg["car"] if tg["car"] is not None else TARGET_DEFAULTS["car"]):
        sugs.append("CAR 不足：适当压缩对公贷款/风险权重高科目，或留存利润补充核心一级资本")
    if tg["nim"] is not None and (ind.get("nim") or 0.0) < tg["nim"]:
        sugs.append("NIM 偏低：提高资产端定价（信用卡/个人贷款占比）或压降高成本负债（同业/NCD）")
    if (ind.get("lcr") or 0.0) < (tg["lcr"] if tg["lcr"] is not None else TARGET_DEFAULTS["lcr"]):
        sugs.append("LCR 承压：增持 Level1 国债/政策性金融债，控制同业负债流出")
    if (ind.get("nsfr") or 0.0) < (tg["nsfr"] if tg["nsfr"] is not None else TARGET_DEFAULTS["nsfr"]):
        sugs.append("NSFR 不足：提升零售存款/长期债券占比，压缩同业资产期限错配")
    if (ind.get("roe") or 0.0) < (tg["roe"] if tg["roe"] is not None else TARGET_DEFAULTS["roe"]):
        sugs.append("ROE 偏低：改善净息差或压降成本收入比")
    eve_tgt = tg["eve"] if tg["eve"] is not None else TARGET_DEFAULTS["eve"]
    if (ind.get("eve") or 0.0) / 100.0 > eve_tgt:
        sugs.append("EVE 超目标：缩短资产久期或增加长端负债，压低利率冲击损失")
    # 同业负债占比没有对外目标字段，用固定监管参考线 30%
    if ind.get("interbank_ratio", 0) > 0.30:
        sugs.append("同业负债依赖偏高：以一般存款或发行债券替代同业负债")
    return sugs or ["各项指标均在目标区间内，维持当前摆布"]



def _enrich_best(payload, targets, source, refined=False,
                 start_score=None, score_gain=None, slsqp=None, plan=None):
    """公共组件已返回完整方案；这里只加路线元信息，不再重拼矩阵。"""
    if not isinstance(payload, dict):
        return None
    best = dict(payload)
    best["source"] = source
    best["refined"] = bool(refined)
    best["start_score"] = start_score
    best["score_gain"] = score_gain
    best["slsqp"] = slsqp
    if plan is not None:
        best["plan"] = plan
    ind = best.get("indicators") or {}
    best["risk_hints"] = risk_hints(ind)
    best["suggestions"] = suggestions(ind, targets)
    # 目标只用于对照展示：给出每项目标的达成情况，不进目标函数、不影响排序
    best["target_gap"] = target_gap(ind, targets)
    return best


def run_calculation(base_bs, targets, mode="algorithm",
                    ppo_path=None, options=None, progress_cb=None):
    """执行一次反向测算：算法路线（ACOR/DE/jSO 粗筛 + 共用 SLSQP）或 BMD 推理路线。

    20261130：公共组件返回的 payload 直接作为 best；engines 不再二次拼矩阵。
    """
    opts = options or {}
    mode = opts.get("mode", mode)

    def _cb(stage, pct, msg):
        if progress_cb:
            progress_cb(stage, pct, msg)

    if mode not in SUPPORTED_MODES:
        raise ValueError(f"不支持的测算模式: {mode}，可选 {SUPPORTED_MODES}")

    _cb("validate", 5, "目标合理性校验（ROE/CAR/LCR/NSFR/EVE + NIM 可选）")
    if not opts.get("_targets_validated"):
        ok, errors = validate_targets(targets)
        if not ok:
            return {"ok": False, "errors": errors, "mode": mode}
    _cb("validate", 15, "目标校验通过")

    dl_error = None
    candidates = []

    # ---- dl 模式：只跑 BMD 策略推理 ----
    if mode == "dl":
        from src.dl_model import run_dl_route
        _cb("dl", 25, "路线B：BMD 策略闭环推理 12 月，累积动作直出 12×65 方案矩阵")
        try:
            dl_out = run_dl_route(targets, base_bs, opts, progress_cb)
        except Exception as dl_err:
            err_msg = str(dl_err).strip().splitlines()[0] if str(dl_err).strip() else repr(dl_err)
            logger.warning("路线B(DL)失败: %s", err_msg)
            return {"ok": False, "errors": [f"路线B失败：{err_msg}"], "mode": mode}
        best_dl = _enrich_best(dl_out, targets, "dl", plan=dl_out.get("plan"))
        _cb("done", 100, "测算完成（路线B BMD 策略推理）")
        # 20261130：只回 best_dl，best 恒为 None——同一份 180KB 结果原先被序列化两遍。
        # 契约：dl 模式读 best_dl；algorithm/acor 模式读 best（best_dl 为对照）。
        return {"ok": True, "mode": mode, "trace": [], "best": None, "best_dl": best_dl}

    # ---- 算法路线：ACOR/DE/jSO 粗筛 → 共用 SLSQP ----
    if mode == "acor":
        _cb("algorithm", 25, "算法引擎：单算法模式（ACOR+DE+jSO 粗筛+SLSQP 精修）")
    else:
        _cb("algorithm", 25, "算法引擎：ACOR+DE+jSO 粗筛+SLSQP 精修启动")
    algo_cands, algo_trace, algo_slsqp_trace = run_algorithm_engine(
        base_bs, targets, opts, progress_cb)
    for c in algo_cands:
        candidates.append({
            "source": c[5], "x": list(c[0]), "indicators": c[1],
            "score": c[2], "detail": c[3], "grade": c[4],
            "payload": c[6] if len(c) > 6 else None,
        })

    # ---- algorithm 模式：并存 BMD 推理路线 ----
    if mode == "algorithm":
        from src.dl_model import run_dl_route
        _cb("dl", 60, "路线B：BMD 策略闭环推理，累积动作直出 12×65")
        try:
            dl_out = run_dl_route(targets, base_bs, opts, progress_cb)
        except Exception as dl_err:
            err_msg = str(dl_err).strip().splitlines()[0] if str(dl_err).strip() else repr(dl_err)
            dl_error = err_msg
            logger.warning("路线B(DL)失败，仅 DL 路线报错，不影响算法结果: %s", err_msg)
            _cb("dl", 75, "路线B失败：DL 路线报错，算法结果继续")
        else:
            candidates.append({
                "source": "dl", "x": list(dl_out.get("x") or []),
                "indicators": dl_out["indicators"], "score": dl_out["score"],
                "detail": dl_out["detail"], "grade": dl_out["grade"],
                "payload": dl_out,
            })

    if not candidates:
        return {"ok": False,
                "errors": ["未能生成有效方案（全部触发红线或引擎异常）"],
                "mode": mode}

    _cb("score", 90, "统一评分择优中")

    def _cand_obj(cand):
        try:
            return _search_objective(cand["indicators"], cand["score"], opts, cand["detail"])
        except Exception:
            return float("inf")

    candidates.sort(key=_cand_obj)
    algo_only = [c for c in candidates if c["source"] != "dl"]
    dl_only = [c for c in candidates if c["source"] == "dl"]
    best = algo_only[0] if algo_only else None

    if best is None:
        best_dl = None
        if dl_only:
            dl_out = dl_only[0]["payload"]
            best_dl = _enrich_best(dl_out, targets, "dl", plan=dl_out.get("plan"))
        if mode == "algorithm" and best_dl is not None:
            return {"ok": True, "mode": mode, "trace": algo_trace,
                    "slsqp_trace": algo_slsqp_trace,
                    "best": None, "best_dl": best_dl}
        return {"ok": False,
                "errors": ["算法路径无有效候选；未使用 DL 结果回退（mode={}）".format(mode)],
                "mode": mode}

    best_src = best["source"]
    x = best["x"]
    score = best["score"]
    best_trace = None
    for _t in (algo_slsqp_trace or []):
        if _t.get("source") != best_src:
            continue
        try:
            if abs(float(_t.get("final_score")) - float(score)) < 0.05:
                best_trace = _t
                break
        except (TypeError, ValueError):
            continue
    best_refined = bool(best_trace.get("refined") and best_trace.get("accepted")) if best_trace else False
    best_start_score = best_trace.get("start_score") if best_trace else None
    best_score_gain = best_trace.get("score_gain") if best_trace else None
    best_slsqp = ({
        "start_score": best_start_score,
        "refined_score": best_trace.get("refined_score"),
        "final_score": best_trace.get("final_score"),
        "start_obj": best_trace.get("start_obj"),
        "refined_obj": best_trace.get("refined_obj"),
        "objective_gain": best_trace.get("objective_gain"),
        "score_gain": best_score_gain,
        "accepted": bool(best_trace.get("accepted")),
        "refined": bool(best_trace.get("refined")),
    } if best_trace else None)

    best_payload = _enrich_best(
        best["payload"], targets, best_src,
        refined=best_refined, start_score=best_start_score,
        score_gain=best_score_gain, slsqp=best_slsqp,
        plan=build_plan(base_bs, x),
    )
    best_payload["x"] = [float(v) for v in x]
    best_payload["obj"] = round(float(_cand_obj(best)), 2)

    best_dl = None
    if dl_only:
        dl_out = dl_only[0]["payload"]
        best_dl = _enrich_best(dl_out, targets, "dl", plan=dl_out.get("plan"))

    _cb("done", 100, "测算完成")
    return {
        "ok": True,
        "mode": mode,
        "trace": algo_trace,
        "slsqp_trace": algo_slsqp_trace,
        "best": best_payload,
        "best_dl": best_dl,
        "best_dl_error": dl_error,
    }
