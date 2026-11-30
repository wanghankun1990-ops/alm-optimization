# -*- coding: utf-8 -*-
"""
api_server.py — 决策中心推理服务（前台交互·任务式进度推送）v20261008

定位：决策中心还没定，本服务即"可替换的决策中心接口"——
  前台（决策中心）通过 HTTP 把 目标/约束/权重/引擎参数/五大引擎前置参数 传进来跑，
  后台异步执行，前台每 2~5s 轮询进度，完成后取结果。
  以后替换成真决策中心时，保持本接口契约即可。

变化（相对旧版）：
  - 测算模式：acor（ACOR/DE/jSO 粗筛 → SLSQP 精修）、algorithm（算法 + BMD 双路线）、dl（仅 BMD）
  - options 支持 engine_pre_params / decision_vars / monthly_red_lines / monthly_shape
  - 结果 best.engine = { inputs: 算法 12 条月度动作摘要（M1..M12；BMD 为 []）,
                         outputs: 指标引擎与久期/NIM 明细 }

启动：
  python3 api_server.py          # http://0.0.0.0:8000
  决策中心前端：http://localhost:8000/
  接口文档：http://localhost:8000/docs

对外暴露的接口（内部决策中心 7 条 + 平台预测受理入口）：
  GET  /                        决策中心前端页面（decision_center.html）
  GET  /api/abm/config_schema   可设置项清单 + 默认值（驱动前台表单）
  POST /api/abm/calculate       提交测算任务（目标+options）→ task_id（异步）
  GET  /api/abm/progress/{id}   查询进度（前台每2~5s轮询）
  GET  /api/abm/result/{id}     取完整结果（完成后）
  POST /api/abm/cancel/{id}     请求取消正在运行的任务
  GET  /api/abm/health          健康检查
  POST /v1/{serviceId}/predict  平台实时预测受理入口（异步；body 平铺或包 feature{}，reqid 原样回传）
"""

import os
import sys
import json
import uuid
import threading
import logging
from logging.handlers import TimedRotatingFileHandler
from datetime import datetime

# 兼容两种启动方式：
#   1) 项目根目录：  python -m uvicorn src.api_server:app
#   2) src 目录内：  python api_server.py
# 前者需要「项目根」在 sys.path（才能 import src.xxx），
# 后者需要「src 目录」在 sys.path（才能 import config / engines）。
_HERE = os.path.dirname(os.path.abspath(__file__))        # .../src
_ROOT = os.path.dirname(_HERE)                            # 项目根
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from starlette.requests import Request  # noqa: E402
from pydantic import BaseModel, ConfigDict  # noqa: E402
from typing import Optional  # noqa: E402

from config import (TARGET_DEFAULTS, DEFAULT_OPTIONS,  # noqa: E402
                    CONFIG_SCHEMA, DYNAMIC_ITEMS, TARGETS_PRC, PRCP_NOTE)
from src.engines import run_calculation, validate_targets  # noqa: E402
from src.indicators import load_base_bs  # noqa: E402

# ---- 统一日志：写 LOG_DIR（默认 /log，NAS 挂载点）并保留控制台输出；
#      目录不存在/不可写时自动回退到仅控制台，保证本地与线上都能起。 ----
def _setup_logging():
    log_dir = os.environ.get("LOG_DIR", "/log")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    try:
        os.makedirs(log_dir, exist_ok=True)
        fh = TimedRotatingFileHandler(
            os.path.join(log_dir, "app.log"), when="midnight",
            backupCount=14, encoding="utf-8", delay=True)
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except (OSError, PermissionError):
        pass  # 未挂载/无写权限（本地开发）→ 仅控制台
    # 接入 uvicorn 访问/错误日志，走 root 的同一套 handler，避免重复输出
    for name in ("uvicorn", "uvicorn.access", "uvicorn.error"):
        lg = logging.getLogger(name)
        for h in list(lg.handlers):
            lg.removeHandler(h)
        lg.setLevel(logging.INFO)
        lg.propagate = True


_setup_logging()
logger = logging.getLogger("abm.api")

app = FastAPI(title="资负反向测算·决策中心推理服务", version="0.3.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------
# 网关前缀兼容：平台实时服务入口规范为 /v1/{serviceId}/predict。
# 网关两种转发行为都兼容，业务路由一行不改：
#   A. 网关剥掉 /v1/{serviceId}/predict 整段 → 容器收到 /api/abm/...（无 predict，原样放行）
#   B. 网关只剥 /v1/{serviceId}、保留 /predict → 容器收到 /predict/api/abm/...（此处剥掉前导 /predict）
# 本地起服务也可直接用 /predict/... 模拟网关带 predict 的场景。
# ------------------------------------------------------------
@app.middleware("http")
async def strip_predict_prefix(request: Request, call_next):
    path = request.scope.get("path", "/")
    # 剥掉前导 /predict 段（容错重复段）；/predict 根 → /（返回前端）
    while path == "/predict" or path.startswith("/predict/"):
        if path == "/predict":
            path = "/"
            break
        path = path[len("/predict"):]
    request.scope["path"] = path
    return await call_next(request)


# 任务状态表（内存，demo 用；生产换 Redis/DB）
TASKS = {}
LOCK = threading.Lock()

FRONTEND = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "decision_center.html")


# ------------------------------------------------------------
# 请求模型
# ------------------------------------------------------------
# 目标缺省值统一在 config.TARGET_DEFAULTS；决策中心输入框也读同一份。
# 20261120：NIM 改为可选目标——只有调用方显式传 targets.nim 才保存；
#           不传时不回退默认值。20261123：ROE 恢复为第四评分项（目标 12%）；
#           ROE 已在评分里，不再另设 τ 二次罚；obj 由四指标评分主导。
#           EVE 默认 0.6（60%）。其余默认值不变：LCR 1.46 / NSFR 1.052 / CAR 0.13。
_TARGET_KEYS = {"roe", "car", "lcr", "nsfr", "nim", "eve"}

class TargetsIn(BaseModel):
    """目标指标（业务人员手动配置；NIM 可选，其余未设用内置默认值）。
    默认值统一取 TARGET_DEFAULTS（config.py），与决策中心界面显示值一致。
    20261120：NIM 不设默认值，显式传入才作为目标；EVE 默认 0.6。
    20261112：CET1 已并入 CAR；额外字段允许进来但由 _legacy_target_guard 拦成 400。"""
    model_config = ConfigDict(extra="allow")
    roe: float = TARGET_DEFAULTS["roe"]      # ROE 净资产收益率目标
    car: float = TARGET_DEFAULTS["car"]      # 资本充足率目标（原 CET1 口径已并入）
    lcr: float = TARGET_DEFAULTS["lcr"]      # 流动性覆盖率目标
    nsfr: float = TARGET_DEFAULTS["nsfr"]    # 净稳定资金比例目标
    nim: Optional[float] = None              # NIM 目标可选；None=不作为目标
    eve: float = TARGET_DEFAULTS["eve"]      # EVE 经济价值变动目标（越低越好）


class CalculateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    targets: TargetsIn
    options: dict = {}   # 前台可配置项（权重/红线/算法参数/五大引擎前置参数等），空=默认


def _unpack_payload(body: dict):
    """解包外部预测请求，兼容两种包裹，不依赖对接人样例：
      1) 平铺：{"targets":{...},"options":{...},"reqid":"..."}
      2) 包壳：{"feature":{"targets":{...},"options":{...}},"reqid":"..."}
    返回 (targets_raw, options_raw, reqid)。targets_raw 为 None 表示调用方未给目标（用默认）。
    """
    if not isinstance(body, dict):
        return None, {}, None
    reqid = body.get("reqid") or body.get("request_id")
    feature = body.get("feature")
    biz = feature if isinstance(feature, dict) else body
    if not isinstance(biz, dict):
        return None, {}, reqid
    reqid = reqid or biz.get("reqid") or biz.get("request_id")
    targets_raw = biz.get("targets")
    options_raw = biz.get("options", {}) or {}
    # 容错：未套 targets 层、直接在 biz 里给了目标字段时，把 biz 当作 targets
    if not isinstance(targets_raw, dict) and any(k in biz for k in _TARGET_KEYS):
        targets_raw = {k: biz[k] for k in _TARGET_KEYS if k in biz}
    return targets_raw, options_raw, reqid


# ------------------------------------------------------------
# 工具
# ------------------------------------------------------------
def _to_python(obj):
    import numpy as np
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return [_to_python(v) for v in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_to_python(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _format_indicators(ind, digits: int = 4):
    """指标值格式化：None 原样保留（久期/ NII 在静态回退时可能为空）。

    T0 静态卡需要保留同事 summary 的 6 位小数（CAR 12.8377%/LCR 1.434315/
    NSFR 1.046810），因此允许传 digits=6；其余结果仍用 4 位控制响应体积。
    """
    out = {}
    for k, v in ind.items():
        if v is None:
            out[k] = None
        elif isinstance(v, (int, float)):
            out[k] = round(float(v), digits) if abs(float(v)) < 10 else round(float(v), 2)
        else:
            out[k] = v
    return out


# 20261110：网关的 JSON 解析器不支持 options 里再嵌套一层对象——遇到会整块丢弃，
# 表现为参数静默回退默认值（如 acor_m=10 实际仍按 m=20、max_iter=15 跑 345 次）。
# 这里放开扁平写法：options 顶层直接给 acor_m / de_np / slsqp_top_n ...，映射进嵌套结构。
_FLAT_ALIASES = {
    "acor_m": ("acor", "m"), "acor_k": ("acor", "k"), "acor_xi": ("acor", "xi"),
    "acor_q": ("acor", "q"),
    "acor_max_iter": ("acor", "max_iter"), "acor_warm_start": ("acor", "warm_start"),
    "acor_xi_decay": ("acor", "xi_decay"), "acor_patience": ("acor", "patience"),
    "de_np": ("de", "np"), "de_f": ("de", "f"), "de_cr": ("de", "cr"),
    "de_max_iter": ("de", "max_iter"), "de_tol": ("de", "tol"),
    "jso_np": ("jso", "np"), "jso_max_eval": ("jso", "max_eval"),
    "jso_max_iter": ("jso", "max_iter"), "jso_p": ("jso", "p"),
    "jso_h": ("jso", "h"), "jso_archive_rate": ("jso", "archive_rate"),
    "jso_f0": ("jso", "f0"), "jso_cr0": ("jso", "cr0"),
    "jso_min_np": ("jso", "min_np"), "jso_warm_start": ("jso", "warm_start"),
    "jso_seed": ("jso", "seed"), "jso_use_archive": ("jso", "use_archive"),
    "engines_de": ("engines", "de"), "engines_jso": ("engines", "jso"),
    "slsqp_max_iter": ("slsqp", "max_iter"), "slsqp_ftol": ("slsqp", "ftol"),
    "slsqp_top_n": ("slsqp", "top_n"),
    "monthly_red_enabled": ("monthly_red_lines", "enabled"),
    "monthly_car_min": ("monthly_red_lines", "car_min"),
    "monthly_lcr_min": ("monthly_red_lines", "lcr_min"),
    "monthly_nsfr_min": ("monthly_red_lines", "nsfr_min"),
    "monthly_roe_min_m12": ("monthly_red_lines", "roe_min_m12"),
    "monthly_roe_drop_max_pp": ("monthly_red_lines", "roe_drop_max_pp"),
    "monthly_penalty_per_pct": ("monthly_red_lines", "penalty_per_pct"),
    "monthly_roe_drop_penalty_per_pct": ("monthly_red_lines", "roe_drop_penalty_per_pct"),
    "monthly_shape_mode": ("monthly_shape", "mode"),
}


def _split_fields(fields):
    """fields 拆解：list 原样；字符串支持 , 与 | 与空格分隔（网关吞逗号时改用 |）。"""
    if isinstance(fields, list):
        return [k for k in fields if isinstance(k, str) and k.strip()]
    if isinstance(fields, str) and fields.strip():
        out = []
        for seg in fields.replace("|", ",").replace(" ", ",").split(","):
            seg = seg.strip()
            if seg and seg not in out:
                out.append(seg)
        return out
    return []


def _merge_options(front_opts):
    """前台 options 与默认合并（深合并）。"""
    import copy
    opts = copy.deepcopy(DEFAULT_OPTIONS)
    for k, v in (front_opts or {}).items():
        if isinstance(v, dict) and isinstance(opts.get(k), dict):
            opts[k].update(v)
        elif k in _FLAT_ALIASES:      # 扁平写法：acor_m → acor.m
            grp, name = _FLAT_ALIASES[k]
            if not isinstance(opts.get(grp), dict):
                opts[grp] = {}
            opts[grp][name] = v
        else:
            opts[k] = v
    return opts


def _extract_scores(detail):
    """从评分 detail 里抽单指标得分，供 baseline / delta 与前端卡片使用。

    返回 [{kpi_code, kpi_name, value, score, weight, weighted_score,
           seg_order, segment_desc, higher_is_better, rule_name}, ...]
    value 口径与评分输入一致（CAR/ROE 为小数，LCR/NSFR 为倍数）；四指标不含 EVE。
    """
    rows = []
    for it in ((detail or {}).get("details") or []):
        if not isinstance(it, dict):
            continue
        rows.append({
            "kpi_code": it.get("kpi_code"),
            "kpi_name": it.get("kpi_name"),
            "value": it.get("current_value"),
            "score": it.get("score"),
            "weight": it.get("weight"),
            "weighted_score": it.get("weighted_score"),
            "seg_order": it.get("seg_order"),
            "segment_desc": it.get("segment_desc"),
            "higher_is_better": it.get("higher_is_better"),
            "rule_name": it.get("rule_name"),
        })
    return rows


# ------------------------------------------------------------
# result 响应瘦身（20261104 / 20261105，20261130 修订）
# 线上网关对响应体有 ~4MB 缓冲上限；全量 result 会因 trace/slsqp_trace 逐代方案
# 达到 10MB+，直接回传会被网关 500。策略：
#   1) trace / slsqp_trace 只留展示必需字段（每代 top3 方案 + 评分明细）；
#   2) best / best_dl 原样返回（real_engine 现只有 monthly/monthly_actions/
#      monthly_shape，前端月度面板要用，无可砍字段；
#      20261130 删掉原 _lighten_detail 的 real_engine.cashflow 砍枝——该键早已不存在，属空砍）；
#   3) 全量 payload 落盘 LOG_DIR/result-{task_id}.json，需要完整明细的对端按路径拉取。
# ------------------------------------------------------------
def _light_plan(p):
    """trace/slsqp_trace 里的单方案：保留展示字段 + 瘦身 detail。"""
    if not isinstance(p, dict):
        return p
    out = {k: p[k] for k in ("score", "obj", "grade", "indicators", "plan_table", "engine")
           if k in p}
    if "detail" in p:
        out["detail"] = p["detail"]
    return out


def _light_trace(trace):
    """trace 瘦身：每代只留 algo/iter/best/top3 + 轻量 top3_plans（原每代 ~400KB）。"""
    out = []
    for t in trace or []:
        if not isinstance(t, dict):
            out.append(t)
            continue
        nt = {k: t[k] for k in ("algo", "iter", "obj", "best", "top3", "n_eval", "np") if k in t}
        if "top3_plans" in t:
            nt["top3_plans"] = [_light_plan(p) for p in t["top3_plans"]]
        out.append(nt)
    return out


def _light_slsqp_trace(trace):
    """SLSQP 逐次精修瘦身：保留来源/前后评分/是否采用 + 两份轻量方案。"""
    out = []
    for t in trace or []:
        if not isinstance(t, dict):
            out.append(t)
            continue
        nt = {k: t[k] for k in ("algo", "iter", "source", "rank", "is_best",
                                "start_score", "refined_score",
                                "final_score", "start_obj", "refined_obj",
                                "objective_gain", "score_gain", "accepted", "refined", "x0", "x")
              if k in t}
        for key in ("start_plan", "refined_plan", "final_plan"):
            if key in t:
                nt[key] = _light_plan(t[key])
        out.append(nt)
    return out


# ------------------------------------------------------------
# T0 基线评分（20261110；20261120 起按配置 12 个月滚动）
# 用 T0 原样（12 个决策倍率全 1.0 = 不做任何投放）走一遍完整评分链路，
# 作为算法 / DL 迭代效果的对比基准。基线只依赖 T0 表，与 targets、options
# 无关，故进程内只算一次（约 10-15s），算法与 DL 两条路线共用同一份。
# ------------------------------------------------------------
_BASELINE = {"data": None}


def _get_t0_baseline():
    """返回 T0 原样方案的指标与评分（结果缓存，失败返回 None）。"""
    if _BASELINE["data"] is not None:
        return _BASELINE["data"]
    try:
        from src.common_bmd.api import evaluate_plan as evaluate_bmd_plan
        from src.common_bmd.metrics import grade_of
        r = evaluate_bmd_plan(None, [1.0] * 12, None, {})
        score = round(float(r["score"]), 2)
        _det = r.get("detail") or {}
        data = {
            "label": f"T0 原样 → {int(r.get('horizon_months') or 12)}M 零新增期末",
            "ratios": [1.0] * 12,
            "score": score,
            "grade": grade_of(score),
            "scores": _extract_scores(_det),
            "score_formula": "总分 = Σ(单指标得分 × 权重) / Σ权重（v14.3 四指标：LCR/NSFR/CAR/ROE，满分 500；EVE 不参评，超过通过线 60% 独立重罚）",
            "indicators": _format_indicators(r.get("indicators") or {}),
            "detail": _to_python(_det),
            "engine": _to_python(r.get("engine") or {}),
            "monthly": _to_python(r.get("monthly") or {}),
            "monthly_actions": _to_python(r.get("monthly_actions") or []),
        }
        _BASELINE["data"] = data
        logger.info("T0 基线评分完成 score=%s grade=%s", score, data["grade"])
        return data
    except Exception as e:
        logger.warning("T0 基线评分失败: %s", e)
        return None


def _dump_full_result(payload, task_id):
    """全量 result 落盘 NAS（LOG_DIR/result-{task_id}.json），供对端按路径取完整明细。"""
    try:
        log_dir = os.environ.get("LOG_DIR", "/log")
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, "result-%s.json" % task_id),
                  "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, default=str)
    except Exception:
        pass  # 落盘失败不阻塞主流程


# ------------------------------------------------------------
# 后台任务执行
# ------------------------------------------------------------
def _delta_scores(base, cur):
    """两条路线各自的基线差：总分、四指标得分差、指标值差。"""
    if not isinstance(base, dict) or not isinstance(cur, dict):
        return None
    bs = {x.get("kpi_code"): x.get("score") for x in (base.get("scores") or []) if isinstance(x, dict)}
    cs = {x.get("kpi_code"): x.get("score") for x in (((cur.get("detail") or {}).get("details")) or []) if isinstance(x, dict)}
    score_delta = (round(float(cur["score"]) - float(base["score"]), 2)
                   if base.get("score") is not None and cur.get("score") is not None else None)
    return {
        "score": score_delta,
        "scores": {k: round(float(cs[k]) - float(bs[k]), 4)
                   for k in bs.keys() & cs.keys() if bs[k] is not None and cs[k] is not None},
        "indicators": {k: ((cur.get("indicators") or {}).get(k) - (base.get("indicators") or {}).get(k))
                       for k in (base.get("indicators") or {}).keys() & (cur.get("indicators") or {}).keys()
                       if (base.get("indicators") or {}).get(k) is not None and (cur.get("indicators") or {}).get(k) is not None},
    }


def _run_task(task_id, targets, options, base_bs=None):
    def progress_cb(stage, pct, msg):
        with LOCK:
            # 检查是否请求取消
            if TASKS[task_id].get("cancelled", False):
                raise RuntimeError("任务已被用户取消")
            TASKS[task_id].update({
                "stage": stage, "percent": pct, "message": msg,
                "updated_at": datetime.now().strftime("%H:%M:%S")})
            # 全量累计历史（进度事件流，供前端“全部历史”展开查看；不截断）
            TASKS[task_id].setdefault("history", []).append({
                "stage": stage, "percent": pct, "message": msg,
                "ts": datetime.now().strftime("%H:%M:%S")})

    try:
        logger.info("任务开始 task_id=%s mode=%s", task_id,
                    (options or {}).get("mode", "algorithm"))
        if base_bs is None:
            base_bs = load_base_bs()
        result = run_calculation(base_bs, targets, options=options,
                                 progress_cb=progress_cb)
        if not result.get("ok"):
            errs = "; ".join(result.get("errors", []))
            logger.warning("测算失败 task_id=%s errors=%s", task_id, errs)
            with LOCK:
                TASKS[task_id].update({
                    "done": True, "success": False,
                    "message": "测算失败：" + errs,
                    "percent": 100})
            return

        best = result.get("best")
        if best is None:
            # 算法路径未产出候选，但 DL 已独立产出：best 必须为空，不得回退成 DL。
            baseline = _get_t0_baseline()
            best_dl = _to_python(result.get("best_dl"))
            payload = {
                "mode": result.get("mode"),
                "objective_formula": "obj = (500 - 四指标规则分(LCR/NSFR/CAR/ROE)) × 1000000 + 红线/EVE罚；评分优先，罚项只做同分 tie-breaker",
                "baseline": baseline,
                "delta": None,
                "trace": result.get("trace", []),
                "slsqp_trace": result.get("slsqp_trace", []),
                "best": None,
                "best_dl": best_dl,
                "best_dl_error": result.get("best_dl_error"),
                "baseline_dl": _to_python((best_dl or {}).get("baseline_dl")) if isinstance(best_dl, dict) else None,
                "delta_dl": _delta_scores((best_dl or {}).get("baseline_dl"), best_dl) if isinstance(best_dl, dict) else None,
                "targets": _to_python(targets),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            _dump_full_result(payload, task_id)
            payload["result_file"] = os.path.join(
                os.environ.get("LOG_DIR", "/log"), "result-%s.json" % task_id)
            payload["trace"] = _light_trace(payload["trace"])
            payload["slsqp_trace"] = _light_slsqp_trace(payload["slsqp_trace"])
            logger.info("测算完成（无算法冠军，DL 独立返回） task_id=%s", task_id)
            with LOCK:
                TASKS[task_id].update({"done": True, "success": True,
                                       "percent": 100, "message": "测算完成（算法无冠军，DL 结果独立）",
                                       "result": payload})
            return

        def _dv_mode(key):
            cfg = ((options or {}).get("decision_vars") or {}).get(key) or {}
            return "fixed" if str(cfg.get("mode", "dynamic")) == "fixed" else "dynamic"

        # best 已经是公共组件 canonical payload：不再逐字段搬运，也不再有 cashflow/tables。
        best = dict(best)
        best["x"] = _to_python(best.get("x") or [])
        best["plan"] = _to_python(best.get("plan") or {})
        best["plan_table"] = _to_python(best.get("plan_table") or [])
        if not best["plan_table"]:
            _bx = best["x"]
            best["plan_table"] = [{
                "name": it["name"], "key": it["key"], "side": it["side"],
                "ratio": round(float(_bx[i]) if i < len(_bx) else 1.0, 4),
                "scale": round(float((best["plan"] or {}).get(it["key"], 0)), 1),
                "mode": _dv_mode(it["key"])}
                for i, it in enumerate(DYNAMIC_ITEMS)]
        best["indicators"] = _format_indicators(best.get("indicators") or {})
        best["detail"] = _to_python(best.get("detail") or {})

        baseline = _get_t0_baseline()
        delta = _delta_scores(baseline, best) if baseline else None

        # SLSQP 结果按最终搜索目标 obj 升序：第 3 段展示和接口共用同一排序。
        # rank=1 且 is_best=true 即算法冠军；候选榜单已并入这里，不再单独返回 candidates。
        slsqp_trace = [dict(t) for t in (result.get("slsqp_trace") or [])
                       if isinstance(t, dict)]
        def _trace_obj(t):
            v = t.get("refined_obj") if t.get("accepted") else t.get("start_obj")
            if v is None:
                v = t.get("start_obj", t.get("refined_obj"))
            if v is None:
                v = 500.0 - float(t.get("final_score") or 0.0)
            return float(v)
        slsqp_trace.sort(key=_trace_obj)
        _best_src = best.get("source")
        _best_score = float(best.get("score") or -1e18)
        _best_obj = float(best.get("obj") if best.get("obj") is not None else _trace_obj(slsqp_trace[0]) if slsqp_trace else -1e18)
        for _i, _t in enumerate(slsqp_trace):
            _t["rank"] = _i + 1
            _t["is_best"] = (
                _t.get("source") == _best_src
                and abs(float(_t.get("final_score") or -1e18) - _best_score) < 0.01
                and abs(_trace_obj(_t) - _best_obj) < 0.01
            )

        best_dl = _to_python(result.get("best_dl"))
        payload = {
            "mode": result["mode"],
            "objective_formula": "obj = (500 - 四指标规则分(LCR/NSFR/CAR/ROE)) × 1000000 + 红线/EVE罚；评分优先，罚项只做同分 tie-breaker",
            "baseline": baseline,
            "delta": delta,
            "trace": result.get("trace", []),
            "slsqp_trace": slsqp_trace,
            "best": best,
            "best_dl": best_dl,
            "best_dl_error": result.get("best_dl_error"),
            "baseline_dl": _to_python((best_dl or {}).get("baseline_dl")) if isinstance(best_dl, dict) else None,
            "delta_dl": _delta_scores((best_dl or {}).get("baseline_dl"), best_dl) if isinstance(best_dl, dict) else None,
            "targets": _to_python(targets),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        logger.info("测算完成 task_id=%s score=%s grade=%s",
                    task_id, payload["best"].get("score"),
                    payload["best"].get("grade"))
        # ---- 20261104 响应瘦身：全量先落盘 NAS，回传轻量版（网关 ~4MB 缓冲限制） ----
        _dump_full_result(payload, task_id)
        payload["result_file"] = os.path.join(
            os.environ.get("LOG_DIR", "/log"), "result-%s.json" % task_id)
        payload["trace"] = _light_trace(payload["trace"])
        payload["slsqp_trace"] = _light_slsqp_trace(payload["slsqp_trace"])
        with LOCK:
            TASKS[task_id].update({"done": True, "success": True,
                                   "percent": 100, "message": "测算完成",
                                   "result": payload})
    except Exception as e:
        logger.exception("任务异常 task_id=%s", task_id)
        with LOCK:
            TASKS[task_id].update({"done": True, "success": False,
                                   "message": f"服务异常: {e}", "percent": 100})


# 20261112：CET1 已整体并入 CAR，目标字段名由 cet1 改为 car。旧调用方若仍传 cet1，
# 必须先报错而不是被白名单静默丢弃（否则会静默回落到 CAR 默认 0.13，结果对不上还查不出）。
_LEGACY_TARGET_KEYS = {"cet1": "car"}


def _legacy_target_guard(targets_raw, reqid=None):
    """检测已弃用的目标字段名；命中返回 400 结构，否则返回 None。"""
    if not isinstance(targets_raw, dict):
        return None
    hits = sorted({k for k in targets_raw
                   if isinstance(k, str) and k.strip().lower() in _LEGACY_TARGET_KEYS})
    if not hits:
        return None
    return {"code": 400,
            "message": "目标字段 cet1 已改名为 car（CET1 指标已并入 CAR 资本充足率），请改用 targets.car",
            "data": {"deprecated_fields": hits,
                     "rename": dict(_LEGACY_TARGET_KEYS),
                     "default_if_omitted": {"car": TARGET_DEFAULTS["car"]},
                     "reqid": reqid}}


def _accept_targets(targets_raw, options_raw, reqid=None):
    """共用受理：目标合并默认 → 前置校验 → 建任务 → 起后台线程 → 返 task_id。
    内部决策中心 calculate 与外部预测入口 /v1/{id}/predict 都走这里，业务计算只执行一次。"""
    legacy = _legacy_target_guard(targets_raw, reqid)
    if legacy:
        logger.warning("拒绝已弃用目标字段 cet1 reqid=%s", reqid)
        return legacy
    clean = {k: v for k, v in (targets_raw or {}).items()
             if k in _TARGET_KEYS and v is not None}
    targets = {**TARGET_DEFAULTS, **clean}
    options = _merge_options(options_raw)
    # ROE 已在四指标评分里；不再注入或解释任何权益增速罚参数。

    base_bs = load_base_bs()
    ok, errors = validate_targets(targets)
    if not ok:
        return {"code": 400, "message": "目标参数校验不通过",
                "data": {"errors": errors, "reqid": reqid}}
    # 已在前置受理校验通过；后台任务不再重复校验，避免同一请求跑两次。
    options["_targets_validated"] = True

    task_id = str(uuid.uuid4())[:8]
    with LOCK:
        TASKS[task_id] = {"stage": "queued", "percent": 0,
                          "message": "任务已提交，排队中", "done": False,
                          "success": False, "reqid": reqid,
                          "history": [],
                          "created_at": datetime.now().strftime("%H:%M:%S")}

    th = threading.Thread(target=_run_task, args=(task_id, targets, options, base_bs),
                          daemon=True)
    th.start()
    logger.info("任务已提交 task_id=%s mode=%s reqid=%s",
                task_id, options.get("mode", "algorithm"), reqid)
    return {"code": 0, "message": "任务已提交",
            "data": {"task_id": task_id, "poll_interval_ms": 5000, "reqid": reqid}}


# ------------------------------------------------------------
# 接口
# ------------------------------------------------------------
@app.get("/")
def index():
    if os.path.exists(FRONTEND):
        return FileResponse(FRONTEND)
    return {"message": "决策中心前端未找到 decision_center.html"}


@app.get("/api/abm/health")
def health():
    return {"code": 0, "message": "ok", "data": {
        "service": "abm-reverse-inference", "status": "running",
        "version": "0.3.1-20261125",
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}}


@app.get("/api/abm/config_schema")
def config_schema():
    """可设置项清单（驱动决策中心表单）。"""
    return {"code": 0, "data": {
        "schema": CONFIG_SCHEMA, "defaults": DEFAULT_OPTIONS,
        "targets_default": TARGET_DEFAULTS,
        # PRCP 数据字典映射：决策中心每个入参 ← PRCP 表.字段（对外接口文档用）
        "prcp_mapping": {
            "targets": TARGETS_PRC,
            "note": PRCP_NOTE,
        }}}


@app.post("/api/abm/calculate")
def calculate(req: CalculateRequest):
    """决策中心前台：提交测算任务 → 返回 task_id（后台异步执行）。"""
    extras = {**((req.model_extra or {})), **((req.targets.model_extra or {}))}
    legacy = _legacy_target_guard(extras, reqid=None)
    if legacy:
        logger.warning("拒绝已弃用目标字段 cet1（/api/abm/calculate）")
        return legacy
    targets_raw = {"roe": req.targets.roe, "car": req.targets.car,
                   "lcr": req.targets.lcr, "nsfr": req.targets.nsfr,
                   "eve": req.targets.eve}
    if req.targets.nim is not None:
        targets_raw["nim"] = req.targets.nim
    return _accept_targets(targets_raw, req.options, reqid=None)


# ------------------------------------------------------------
# 平台实时预测受理入口：POST /v1/{serviceId}/predict
# 平台异步调用（带 predict）。serviceId 仅作路径占位，不参与业务；
# body 平铺或包 feature{} 均由 _unpack_payload 解包；reqid 接住并原样回传。
# 受理码 / 任务字段名 / 轮询路径等平台约定，待对接人样例回来后在此对齐。
# ------------------------------------------------------------
@app.post("/v1/{service_id}/predict")
async def predict_accept(service_id: str, request: Request):
    body = await request.json()
    handled = _handle_action(body) if isinstance(body, dict) else None
    if handled is not None:
        return handled
    targets_raw, options_raw, reqid = _unpack_payload(body)
    return _accept_targets(targets_raw, options_raw, reqid=reqid)


def _handle_action(body: dict):
    """统一处理 action 轮询（根 / 与 /v1/{id}/predict 共用）。
    返回 dict 表示已处理（进度/结果/参数错误）；返回 None 表示不是 action 请求，继续走提交。
    """
    task_id = body.get("task_id") or body.get("id")
    action = body.get("action") or body.get("type")
    if not action:
        return None
    if not task_id:
        return {"code": 400, "message": "缺少 task_id", "data": {"action": action}}

    if action in ("progress", "query", "status"):
        with LOCK:
            t = TASKS.get(task_id)
            if not t:
                return {"code": 404, "message": "任务不存在", "data": {"task_id": task_id}}
            return {"code": 0, "data": {
                "task_id": task_id, "reqid": t.get("reqid"), "stage": t["stage"],
                "percent": t["percent"], "message": t["message"],
                "done": t["done"], "success": t.get("success", False),
                "cancelled": t.get("cancelled", False),
                "created_at": t.get("created_at", ""),
                "updated_at": t.get("updated_at", t.get("created_at", "")),
                "history_count": len(t.get("history", [])),
                "history": t.get("history", [])[-50:]}}

    if action in ("result", "get_result"):
        with LOCK:
            t = TASKS.get(task_id)
            if not t:
                return {"code": 404, "message": "任务不存在", "data": {"task_id": task_id}}
            if not t["done"]:
                return {"code": 202, "message": "任务未完成",
                        "data": {"reqid": t.get("reqid"), "task_id": task_id,
                                 "percent": t["percent"], "message": t["message"]}}
            if not t.get("success"):
                return {"code": 500, "message": t["message"],
                        "data": {"reqid": t.get("reqid"), "task_id": task_id}}
            payload = dict(t["result"])
            payload["reqid"] = t.get("reqid")
            fields = body.get("fields")
            flist = _split_fields(fields)
            keep = None
            if flist:
                keep = ["reqid", "baseline", "delta"] + [k for k in flist
                                    if k in payload and k != "reqid"]
            if keep:
                payload = {k: payload[k] for k in keep}
            return {"code": 0, "data": payload}

    return {"code": 400, "message": "不支持的 action（可用 progress / result）",
            "data": {"action": action, "task_id": task_id}}


# 网关适配：网关只把 POST 打到根 /（剥掉 /v1/{serviceId}/predict），且未给 GET 轮询
# 配路由。对外统一只用这一个 POST：body 里 action 区分 提交 / 查进度 / 取结果，
# 不依赖 GET 和额外路径；无 action 时默认走提交受理。
@app.post("/")
async def predict_accept_root(request: Request):
    try:
        body = await request.json()      # 探测/空 body 容错为空 dict
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    handled = _handle_action(body)
    if handled is not None:
        return handled

    # 默认：提交受理
    targets_raw, options_raw, reqid = _unpack_payload(body)
    return _accept_targets(targets_raw, options_raw, reqid=reqid)


@app.get("/api/abm/progress/{task_id}")
def progress(task_id: str):
    """查询进度（前台每 2~5s 轮询）。"""
    with LOCK:
        t = TASKS.get(task_id)
        if not t:
            raise HTTPException(404, "任务不存在")
        return {"code": 0, "data": {
            "task_id": task_id, "reqid": t.get("reqid"), "stage": t["stage"],
            "percent": t["percent"], "message": t["message"],
            "done": t["done"], "success": t.get("success", False),
            "cancelled": t.get("cancelled", False),
            "created_at": t.get("created_at", ""),
            "updated_at": t.get("updated_at", t.get("created_at", "")),
            "history_count": len(t.get("history", [])),
            # 轮询默认只回最近 50 条，全量走 /api/abm/progress/{id}/history
            "history": t.get("history", [])[-50:]}}


@app.get("/api/abm/progress/{task_id}/history")
def progress_history(task_id: str):
    """取某任务的【全量】进度历史（前端展开“全部历史”时调用）。"""
    with LOCK:
        t = TASKS.get(task_id)
        if not t:
            raise HTTPException(404, "任务不存在")
        return {"code": 0, "data": {
            "task_id": task_id,
            "history_count": len(t.get("history", [])),
            "history": t.get("history", [])}}


@app.post("/api/abm/cancel/{task_id}")
def cancel_task(task_id: str):
    """取消正在运行的任务。"""
    with LOCK:
        t = TASKS.get(task_id)
        if not t:
            raise HTTPException(404, "任务不存在")
        if t["done"]:
            return {"code": 0, "message": "任务已结束，无需取消"}
        t["cancelled"] = True
        t["message"] = "任务已请求取消，正在停止..."
    return {"code": 0, "message": "取消请求已发送"}


@app.get("/api/abm/result/{task_id}")
def result(task_id: str, fields: str = None):
    """取结果（任务完成后）。支持 ?fields=best,slsqp_trace 白名单按需取顶层键，不传=全量。"""
    with LOCK:
        t = TASKS.get(task_id)
        if not t:
            raise HTTPException(404, "任务不存在")
        if not t["done"]:
            return {"code": 202, "message": "任务未完成",
                    "data": {"reqid": t.get("reqid"), "task_id": task_id,
                             "percent": t["percent"], "message": t["message"]}}
        if not t.get("success"):
            return {"code": 500, "message": t["message"],
                    "data": {"reqid": t.get("reqid"), "task_id": task_id}}
        result_payload = dict(t["result"])
        result_payload["reqid"] = t.get("reqid")
        # 方案A：GET 版同样支持 fields 白名单（, 或 | 分隔），不存在的键自动忽略
        flist = _split_fields(fields)
        if flist:
            keep = ["reqid", "baseline", "delta"] + [k for k in flist
                                if k in result_payload and k != "reqid"]
            result_payload = {k: result_payload[k] for k in keep}
        return {"code": 0, "data": result_payload}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    print(f"[api] 决策中心推理服务启动：http://0.0.0.0:{port}")
    print(f"[api] 决策中心前端：http://localhost:{port}/")
    uvicorn.run(app, host="0.0.0.0", port=port)
