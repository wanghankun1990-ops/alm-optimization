# -*- coding: utf-8 -*-
"""
config.py — 资负反向测算系统·全局配置（20261130 清理版）

口径：
  1. 指标引擎仍按真实监管公式计算；科目名称/末级映射统一从根 data/engine_params_real.json 读取。
  2. DYNAMIC_MAP：8 类动态摆布科目 → 真实明细科目组（S 编号）映射。
  3. EVE_PASS_THRESHOLD：唯一对外的引擎前置参数（EVE 通过线）；其余前置参数由
     colleague 引擎按 engine_params_real.json 与利率曲线内部固定，不再经接口传入。
  4. 测算路线为 algorithm（ACOR + DE 粗筛 → SLSQP 精修）或 BMD（BmdRuntime）。
"""
import os

# ============================================================
# 1. 摆布项定义（参与动态摆布的科目 + 固定科目）
# ============================================================
# 8. 决策变量定义（决策中心可配置）
#     同事引擎的真实决策账户只有 12 个（3 个 B + 9 个 K）：
#       司库债券 3 末级 / 同业负债 5 末级 / 央行借款 4 末级
#     所有者权益是固定平衡项，不是第 13 个决策账户，也不产生注资/分红动作。
# ============================================================
DYNAMIC_ITEMS = [
    # ---- 司库债券（父级 S010102010200 2.1.2司库债券）----
    {"key": "treasury_ac",    "name": "2.1.2.1AC",                "side": "asset", "bound": (1.0, 1.5)},
    {"key": "treasury_fvoci", "name": "2.1.2.2FVOCI",             "side": "asset", "bound": (1.0, 1.5)},
    {"key": "treasury_fvtpl", "name": "2.1.2.3FVTPL",             "side": "asset", "bound": (1.0, 1.5)},
    # ---- 同业负债（父级 S020102010000 2.2.1同业负债）----
    {"key": "ib_money",       "name": "2.2.1.1货币市场同业拆入",  "side": "liab", "bound": (1.0, 1.5)},
    {"key": "ib_repo",        "name": "2.2.1.2货币市场债券回购",  "side": "liab", "bound": (1.0, 1.5)},
    {"key": "ib_ncd",         "name": "2.2.1.3同业存单（NCD）",   "side": "liab", "bound": (1.0, 1.5)},
    {"key": "ib_dep",         "name": "2.2.1.4同业存款",          "side": "liab", "bound": (1.0, 1.5)},
    {"key": "ib_bill",        "name": "2.2.1.5票据转贴现回购",    "side": "liab", "bound": (1.0, 1.5)},
    # ---- 央行借款（父级 S020102020000 2.2.2央行借款）----
    {"key": "cb_omo",         "name": "2.2.2.1公开市场回购（买断）", "side": "liab", "bound": (1.0, 1.5)},
    {"key": "cb_mlf",         "name": "2.2.2.2中期借贷便利（MLF）",   "side": "liab", "bound": (1.0, 1.5)},
    {"key": "cb_struct",      "name": "2.2.2.3结构性货币政策工具",    "side": "liab", "bound": (1.0, 1.5)},
    {"key": "cb_redisc",      "name": "2.2.2.4票据再贴现回购",      "side": "liab", "bound": (1.0, 1.5)},
    # ---- 所有者权益（平衡项，默认固定）----
    {"key": "equity",         "name": "所有者权益",              "side": "equity", "bound": (0.9, 1.1)},
]

# 月度形状（前后两段 24 维）：每个受控账户拆成「前 6 月目标倍率 / 后 6 月目标倍率」。
# 只对 12 个受控账户生成，equity 是平衡项不参与；固定账户由 decision_vars 直接填同一值。
# 月度增量：
#   前 6 月：B_T0 * (early - 1) / 6
#   后 6 月：B_T0 * (late - early) / 6
# 这样 M6 累计 = B_T0*(early-1)，M12 累计 = B_T0*(late-1)，年度总量由 late 守住。
MONTHLY_SHAPE_ITEMS = []
for _it in DYNAMIC_ITEMS:
    if _it["key"] == "equity":
        continue
    for _seg, _label in (("early", "前6月"), ("late", "后6月")):
        MONTHLY_SHAPE_ITEMS.append({
            "key": f"{_it['key']}__{_seg}",
            "account": _it["key"],
            "segment": _seg,
            "side": _it["side"],
            "bound": _it["bound"],
            "name": f"{_it['name']}·{_label}",
        })

# ============================================================
# 6.5 决策变量（末级科目）→ 明细科目 S 编号映射
#     每个决策变量 = 一个标黄末级科目（engine_params.csv 的 S 编号）
# ============================================================
DYNAMIC_MAP = {
    # ---- 司库债券（LCR标黄 2.1.2）----
    "treasury_ac":    ["S010102010201"],   # 2.1.2.1AC
    "treasury_fvoci": ["S010102010202"],   # 2.1.2.2FVOCI
    "treasury_fvtpl": ["S010102010203"],   # 2.1.2.3FVTPL
    # ---- 同业负债（LCR标黄 2.2.1）----
    "ib_money":       ["S020102010100"],   # 2.2.1.1货币市场同业拆入
    "ib_repo":        ["S020102010200"],   # 2.2.1.2货币市场债券回购
    "ib_ncd":         ["S020102010300"],   # 2.2.1.3同业存单（NCD）
    "ib_dep":         ["S020102010400"],   # 2.2.1.4同业存款
    "ib_bill":        ["S020102010500"],   # 2.2.1.5票据转贴现回购
    # ---- 央行借款（LCR标黄 2.2.2）----
    "cb_omo":         ["S020102020100"],   # 2.2.2.1公开市场回购（买断）
    "cb_mlf":         ["S020102020200"],   # 2.2.2.2中期借贷便利（MLF）
    "cb_struct":      ["S020102020300"],   # 2.2.2.3结构性货币政策工具
    "cb_redisc":      ["S020102020400"],   # 2.2.2.4票据再贴现回购
    # ---- 所有者权益（LCR标黄，平衡项）----
    "equity":         ["S030000000000"],   # 所有者权益
}

# ============================================================
# 7. 目标默认值 / 数据与模型路径
# ============================================================
# 决策中心目标输入框与后端缺省共用这一份；NIM 不设默认值，显式传入才启用。
TARGET_DEFAULTS = {
    "car": 0.13,
    "roe": 0.12,
    "eve": 0.60,
    "nsfr": 1.052,
    "lcr": 1.46,
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
ROOT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")
ENGINE_PARAMS_REAL = os.path.join(ROOT_DATA_DIR, "engine_params_real.json")

# ============================================================
# 6.6 科目名称/末级映射（engine_params_real.json：唯一参数源）
#     供决策中心展示“每个决策变量对应的项目名称”
# ============================================================
_S_NAME_MAP = {}
try:
    import json as _json
    with open(ENGINE_PARAMS_REAL, "r", encoding="utf-8") as _f:
        _params = _json.load(_f)
    for _sid, _info in _params.items():
        _S_NAME_MAP[_sid] = {
            "name": (_info.get("name") or "").strip(),
            "leaf": "是" if _info.get("is_leaf") else "否",
        }
except Exception:
    _S_NAME_MAP = {}

# ============================================================
# 7.5 EVE 通过线（全项目唯一对外的“引擎前置参数”）
# ============================================================
# 20261130 治理：原 ENGINE_PRE_PARAMS 的 10 个字段里只有 eve_pass_threshold 被
# 真正读取（algorithms._eve_threshold_pct），其余 9 个（eve_base_rate /
# eve_scenarios / eve_tier1_capital / eve_scenario_mode / eve_placeholder_shock /
# lcr_inflow_cap_ratio / tax_rate / pl_items / roe_net_asset）全项目零读取：
#   · EVE 的基期利率、情景冲击、Tier1 全部由 colleague 引擎按
#     engine_params_real.json + 利率曲线算，不需要前台传；
#   · LCR 流入折算上限、税率、损益项由各引擎内部口径固定，改这里也不生效。
# 因此撤掉该字典，只保留这条真正生效的通过线。
# 20261130 口径统一：罚线抬到 60%，与 targets.eve 的展示目标（TARGET_DEFAULTS['eve']=0.60）
# 对齐，避免同一结果“目标表显示达成、obj 里被判超线重罚”。原 15%（巴塞尔 IRRBB 常用
# 容忍量级）不再作为罚线；若将来要恢复监管口径，改这一个常量即可。
EVE_PASS_THRESHOLD = 0.60   # △EVE/Tier1 ≤ 60% 视为达标（对齐 targets.eve）


# ============================================================
# 8. 决策中心可配置项（前台表单可调，对齐文档参数表）
# ============================================================
# ROE 是四指标评分项，数值口径 g=E_H/E_0−1，满分目标 12%。
# 不再另设权益增速 τ 的二次罚：ROE 已在评分里，重复惩罚会让 obj 与评分打架。
# 目标函数由 score 主导，红线/EVE 仅作可行性罚项。

DEFAULT_OPTIONS = {
    # --- 测算模式（20261119 方案 B：ACOR/DE/jSO 三路粗筛 + 共用 SLSQP） ---
    "mode": "algorithm",
    "n_candidates": 6,                 # 内部候选截断上限（响应不再返回 candidates，排序看 slsqp_trace）

    # --- 决策变量定义（决策中心可配置：哪些科目由算法优化，哪些固定） ---
    # 用户传了参数（mode=fixed + value）= 固定值，不参与算法优化；
    # 用户没设置（mode=dynamic）= 决策变量，由 ACOR/DE/jSO+SLSQP 优化。
    # 决策变量 = LCR 表标黄的末级科目（司库债券 3 + 同业负债 5 + 央行借款 4）
    "decision_vars": {
        "treasury_ac":    {"mode": "dynamic", "value": 1.0},
        "treasury_fvoci": {"mode": "dynamic", "value": 1.0},
        "treasury_fvtpl": {"mode": "dynamic", "value": 1.0},
        "ib_money":       {"mode": "dynamic", "value": 1.0},
        "ib_repo":        {"mode": "dynamic", "value": 1.0},
        "ib_ncd":         {"mode": "dynamic", "value": 1.0},
        "ib_dep":         {"mode": "dynamic", "value": 1.0},
        "ib_bill":        {"mode": "dynamic", "value": 1.0},
        "cb_omo":         {"mode": "dynamic", "value": 1.0},
        "cb_mlf":         {"mode": "dynamic", "value": 1.0},
        "cb_struct":      {"mode": "dynamic", "value": 1.0},
        "cb_redisc":      {"mode": "dynamic", "value": 1.0},
        "equity":         {"mode": "fixed",   "value": 1.0},
    },

    # --- 月度红线（软约束：只做同分 tie-breaker，不压过年度评分）---
    # 阈值默认继承年度评分红线：CAR 11% / LCR 1.20 / NSFR 1.00 / ROE 6%。
    # ROE 是累计增速，前 11 个月不做绝对下限，只检查 M12；断崖按环比跌幅检查。
    "monthly_red_lines": {
        "enabled": 1,
        "car_min": 0.11,
        "lcr_min": 1.20,
        "nsfr_min": 1.00,
        "roe_min_m12": 0.06,
        "roe_drop_max_pp": 2.0,
        "penalty_per_pct": 20.0,
        "roe_drop_penalty_per_pct": 20.0,
    },

    # --- 月度形状（none=12 维年度均摊；two_segment=前后两段 24 维）---
    "monthly_shape": {"mode": "none"},

    # --- 四性权重（奖励函数选择，合计=1） ---
    "quadrature_weights": {"profitability": 0.40, "safety": 0.25,
                           "policy": 0.20, "liquidity": 0.15},

    # --- 红线硬约束（指标及相应范围，开关+阈值） ---
    "red_lines": {"interbank_liab_ratio_max": 0.3333, "ldr_max": 1.10,
                  "balance_tol": 1.0},

    # --- 重惩罚约束（分级危险区） ---
    "heavy_penalty": {"lcr_warn": 1.30, "car_warn": 0.112, "interbank_warn": 0.30},

    # --- 平滑性约束（各决策变量倍率变动容忍度，v6.1 评分暂未启用，保留兼容） ---
    "smoothness": {
        "treasury_ac": 0.15, "treasury_fvoci": 0.15, "treasury_fvtpl": 0.15,
        "ib_money": 0.20, "ib_repo": 0.20, "ib_ncd": 0.15,
        "ib_dep": 0.20, "ib_bill": 0.20,
        "cb_omo": 0.20, "cb_mlf": 0.20, "cb_struct": 0.20, "cb_redisc": 0.20},

    # --- 算法引擎参数（ACOR 蚁群，文档推荐区间） ---
    # 20261130：删 rho（信息素挥发系数——本实现无信息素矩阵，属占位）与
    # parallel（A1 已改代内串行，开关无意义）。
    "acor": {"m": 20, "k": 5, "xi": 0.5, "q": 0.25, "max_iter": 15,
             "warm_start": 1, "xi_decay": 1, "patience": 3},
    # --- 算法引擎参数（DE 差分进化，方案 B 降预算） ---
    "de": {"np": 12, "f": 0.6, "cr": 0.75, "max_iter": 5, "tol": 1e-6},
    # --- 算法引擎参数（jSO 全局搜索） ---
    "jso": {"np": 14, "max_eval": 120, "max_iter": 30, "p": 0.11, "h": 6,
            "archive_rate": 1.0, "f0": 0.5, "cr0": 0.5, "min_np": 4,
            "warm_start": 1, "seed": 42, "use_archive": 1},
    # --- 算法引擎参数（SLSQP 精修） ---
    # 20261028 性能优化①：max_iter 10→3。SLSQP 有限差分梯度每迭代≈13 次完整评估，
    # 是全链路最大耗时源（占评估次数 80%）；3 次迭代足够做局部精修，总时长省 ~55%。
    # 20261028 性能优化②：ftol 1e-6→1e-3，允许提前收敛（实测 maxiter 内跑满，ftol 作用有限）。
    # 20261028 性能优化③：max_iter 3→1。实测 ftol 放宽不减少迭代，SLSQP 每次仍跑满 maxiter；
    # 粗筛 ACOR/DE 已给出大方向，SLSQP 只做 1 次迭代收尾（局部微调），SLSQP 阶段 ~80s→~25s。
    # 20261119 方案 B：三源合并后共用一次 SLSQP，top_n=3 对应 ACOR/DE/jSO 各取 1 个起点。
    # 可通过 options.slsqp.max_iter 按需覆盖（0 表示跳过 SLSQP 精修）。
    "slsqp": {"max_iter": 1, "ftol": 1e-3, "top_n": 3},

    # --- 算法来源开关（方案 B：三路粗筛） ---
    "engines": {"de": 1, "jso": 1},


    # --- EVE 通过线（唯一真正生效的引擎前置参数；其余前置参数已撤，见 7.5） ---
    "engine_pre_params": {
        "eve_pass_threshold": 0.60,   # △EVE/Tier1 ≤ 60% 达标（与 targets.eve 对齐）
    },
}

# ============================================================
# PRCP 数据字典映射（决策中心每个入参 ← PRCP 表.字段）
# 说明：标【确定】= 字典字段名完全对应；标【建议】= 语义对应，落点待业务确认
# ============================================================
# 4 个目标参数 → prcp_reverse_target（反向测算·目标表）
TARGETS_PRC = {
    "net_profit": "prcp_reverse_target.target_value（kpi_code='net_profit'）【待 PRCP 侧核对：仓库内无直接证据】",
    "total_asset": "prcp_reverse_target.target_value（kpi_code='total_asset'）【待 PRCP 侧核对：仓库内无直接证据】",
    "car": "prcp_reverse_target.target_value（kpi_code='REG_CAR'）【待 PRCP 侧核对：编码沿用决策中心截图推断，仓库内无直接证据】",
    "nim": "prcp_reverse_target.target_value（kpi_code='nim'）【待 PRCP 侧核对：仓库内无直接证据】",
    "roe": "prcp_reverse_target.target_value（kpi_code='REG_ROE'）【待 PRCP 侧核对：仓库内无直接证据】",
    "eve": "prcp_reverse_target.target_value（kpi_code='REG_EVE'）【待 PRCP 侧核对：仓库内无直接证据】",
    "nsfr": "prcp_reverse_target.target_value（kpi_code='REG_NSFR'）【待 PRCP 侧核对：仓库内无直接证据】",
    "lcr": "prcp_reverse_target.target_value（kpi_code='REG_LCR'）【待 PRCP 侧核对：仓库内无直接证据】",
}
# 数据日期（决策中心选某月）→ 方案/数据基准
PRCP_NOTE = {
    "data_date": "prcp_reverse_scheme.data_date（方案数据日期）；基准余额取自 prcp_data_balance.data_date【待 PRCP 侧核对：仓库内无 DDL/样例，运行时实际读本地 T0.xlsx】",
    "base_bs": "prcp_data_balance（coa_node_id × data_date：current_balance 当前余额 / avg_balance 月均）【待 PRCP 侧核对：表名/字段名未在仓库内验证】",
    "engine_coeff": "prcp_lcr/nsfr/cet1/eve/nim/roe_param（scheme_code+node_code+data_date 逐科目系数）【待 PRCP 侧核对：表名/字段名未在仓库内验证；cet1_param 为存量物理表名】",
}

# 前台表单元数据（驱动决策中心表单渲染：中文标签/类型/范围/默认值）
# 每项含 prcp 键 = 该入参在 PRCP 数据字典里的来源（表.字段），供对外接口文档展示
CONFIG_SCHEMA = {
    "mode": {"label": "引擎执行方式", "type": "select", "default": "algorithm",
             "options": [["algorithm", "双引擎同时（ACOR+DE+jSO+SLSQP）"],
                         ["acor", "单算法（ACOR+DE+jSO+SLSQP）"],
                         ["dl", "单深度学习（BMD 策略推理，直出 12×65）"]],
             "prcp": "prcp_reverse_scheme.algorithm（方案算法）【确定】"},
    "n_candidates": {"label": "内部候选截断上限", "type": "int", "min": 1, "max": 20,
                    "default": 6,
                    "prcp": "prcp_model_param（param_code='n_candidates'，param_category='OPTIMIZER'）【建议】"},
    "decision_vars": {
        # ---- 司库债券（LCR标黄 2.1.2）----
        "treasury_ac":    {"label": "2.1.2.1AC（司库债券）", "type": "decision_var", "mode_default": "dynamic", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S010102010201，配置了 annual_growth_rate 即固定；未配置即算法优化）【建议】"},
        "treasury_fvoci": {"label": "2.1.2.2FVOCI（司库债券）", "type": "decision_var", "mode_default": "dynamic", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S010102010202，同上）【建议】"},
        "treasury_fvtpl": {"label": "2.1.2.3FVTPL（司库债券）", "type": "decision_var", "mode_default": "dynamic", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S010102010203，同上）【建议】"},
        # ---- 同业负债（LCR标黄 2.2.1）----
        "ib_money":       {"label": "2.2.1.1货币市场同业拆入", "type": "decision_var", "mode_default": "dynamic", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S020102010100，同上）【建议】"},
        "ib_repo":        {"label": "2.2.1.2货币市场债券回购", "type": "decision_var", "mode_default": "dynamic", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S020102010200，同上）【建议】"},
        "ib_ncd":         {"label": "2.2.1.3同业存单（NCD）", "type": "decision_var", "mode_default": "dynamic", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S020102010300，同上）【建议】"},
        "ib_dep":         {"label": "2.2.1.4同业存款", "type": "decision_var", "mode_default": "dynamic", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S020102010400，同上）【建议】"},
        "ib_bill":        {"label": "2.2.1.5票据转贴现回购", "type": "decision_var", "mode_default": "dynamic", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S020102010500，同上）【建议】"},
        # ---- 央行借款（LCR标黄 2.2.2）----
        "cb_omo":         {"label": "2.2.2.1公开市场回购（买断）", "type": "decision_var", "mode_default": "dynamic", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S020102020100，同上）【建议】"},
        "cb_mlf":         {"label": "2.2.2.2中期借贷便利（MLF）", "type": "decision_var", "mode_default": "dynamic", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S020102020200，同上）【建议】"},
        "cb_struct":      {"label": "2.2.2.3结构性货币政策工具", "type": "decision_var", "mode_default": "dynamic", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S020102020300，同上）【建议】"},
        "cb_redisc":      {"label": "2.2.2.4票据再贴现回购", "type": "decision_var", "mode_default": "dynamic", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S020102020400，同上）【建议】"},
        # ---- 所有者权益（LCR标黄，平衡项，默认固定）----
        "equity":         {"label": "所有者权益", "type": "decision_var", "mode_default": "fixed", "value_default": 1.0,
                            "prcp": "prcp_sim_node_config（S030000000000，同上）【建议】"},
    },
    "monthly_red_lines": {
        "enabled":      {"label": "月度红线软约束(0关/1开)", "type": "int", "min": 0, "max": 1, "default": 1,
                         "prcp": "prcp_model_param（param_code='monthly_red_enabled'）【建议】"},
        "car_min":      {"label": "月度 CAR 下限", "type": "float", "min": 0.0, "max": 0.3, "step": 0.001, "default": 0.11,
                         "prcp": "prcp_reverse_target（月度 CAR 红线）【建议】"},
        "lcr_min":      {"label": "月度 LCR 下限", "type": "float", "min": 0.0, "max": 2.0, "step": 0.01, "default": 1.20,
                         "prcp": "prcp_reverse_target（月度 LCR 红线）【建议】"},
        "nsfr_min":     {"label": "月度 NSFR 下限", "type": "float", "min": 0.0, "max": 2.0, "step": 0.01, "default": 1.00,
                         "prcp": "prcp_reverse_target（月度 NSFR 红线）【建议】"},
        "roe_min_m12":  {"label": "M12 ROE 下限", "type": "float", "min": -0.5, "max": 0.5, "step": 0.001, "default": 0.06,
                         "prcp": "prcp_reverse_target（M12 ROE 红线）【建议】"},
        "roe_drop_max_pp": {"label": "ROE 月度最大环比跌幅(pp)", "type": "float", "min": 0.0, "max": 20.0, "step": 0.1, "default": 2.0,
                            "prcp": "prcp_model_param（param_code='roe_drop_max_pp'）【建议】"},
        "penalty_per_pct": {"label": "缺口罚分/百分点", "type": "float", "min": 0.0, "max": 100000.0, "step": 1.0, "default": 20.0,
                            "prcp": "prcp_model_param（param_code='monthly_penalty_per_pct'）【建议】"},
        "roe_drop_penalty_per_pct": {"label": "ROE 跌幅罚分/百分点", "type": "float", "min": 0.0, "max": 100000.0, "step": 1.0, "default": 20.0,
                                     "prcp": "prcp_model_param（param_code='roe_drop_penalty_per_pct'）【建议】"},
    },
    "monthly_shape": {
        "mode": {"label": "月度形状", "type": "select",
                 "options": {"none": "无（12 维年度均摊）",
                             "two_segment": "前后两段（24 维：前 6 月 / 后 6 月）"},
                 "default": "none",
                 "prcp": "prcp_model_param（param_code='monthly_shape_mode'）【建议】"},
    },
    "quadrature_weights": {
        "profitability": {"label": "盈利性权重", "type": "float", "min": 0, "max": 1, "step": 0.05, "default": 0.40,
                          "prcp": "prcp_reverse_target.weight（归入盈利性指标的权重）【建议】"},
        "safety":        {"label": "安全性权重", "type": "float", "min": 0, "max": 1, "step": 0.05, "default": 0.25,
                          "prcp": "prcp_reverse_target.weight（归入安全性指标的权重）【建议】"},
        "policy":        {"label": "政策性权重", "type": "float", "min": 0, "max": 1, "step": 0.05, "default": 0.20,
                          "prcp": "prcp_reverse_target.weight（归入政策性指标的权重）【建议】"},
        "liquidity":     {"label": "流动性权重", "type": "float", "min": 0, "max": 1, "step": 0.05, "default": 0.15,
                          "prcp": "prcp_reverse_target.weight（归入流动性指标的权重）【建议】"}},
    "red_lines": {
        "interbank_liab_ratio_max":  {"label": "同业负债占比上限", "type": "float", "min": 0.2, "max": 0.5, "step": 0.005, "default": 0.3333,
                                      "prcp": "prcp_reverse_target（kpi='同业占比'，constraint_type='MAX'）【建议】"},
        "ldr_max":                   {"label": "存贷比上限", "type": "float", "min": 0.9, "max": 1.3, "step": 0.01, "default": 1.10,
                                      "prcp": "prcp_reverse_target（kpi='存贷比'，constraint_type='MAX'）【建议】"}},
    "acor": {
        "m":       {"label": "蚂蚁数 m", "type": "int", "min": 10, "max": 50, "default": 20,
                    "prcp": "prcp_model_param（param_code='acor_m'，OPTIMIZER）【建议】"},
        "k":       {"label": "精英档案 k", "type": "int", "min": 5, "max": 25, "default": 5,
                    "prcp": "prcp_model_param（param_code='acor_k'）【建议】"},
        "xi":      {"label": "高斯核宽度 ξ", "type": "float", "min": 0.4, "max": 0.6, "step": 0.05, "default": 0.5,
                    "prcp": "prcp_model_param（param_code='acor_xi'）【建议】"},
        "q":       {"label": "精英权重因子 q", "type": "float", "min": 0.2, "max": 0.3, "step": 0.02, "default": 0.25,
                    "prcp": "prcp_model_param（param_code='acor_q'）【建议】"},
        "max_iter": {"label": "最大迭代代数", "type": "int", "min": 10, "max": 250, "default": 15,
                     "prcp": "prcp_model_param（param_code='acor_max_iter'）【建议】"},
        "warm_start": {"label": "灵敏度热启动(0关/1开)", "type": "int", "min": 0, "max": 1, "default": 1,
                       "prcp": "prcp_model_param（param_code='acor_warm_start'）【建议】"},
        "xi_decay": {"label": "ξ自适应衰减(0关/1开)", "type": "int", "min": 0, "max": 1, "default": 1,
                     "prcp": "prcp_model_param（param_code='acor_xi_decay'）【建议】"},
        "patience": {"label": "早停耐心代数(0关)", "type": "int", "min": 0, "max": 20, "default": 3,
                     "prcp": "prcp_model_param（param_code='acor_patience'）【建议】"}},
    "de": {
        "np":       {"label": "种群规模 NP", "type": "int", "min": 10, "max": 150, "default": 12,
                     "prcp": "prcp_model_param（param_code='de_np'）【建议】"},
        "f":        {"label": "缩放因子 F", "type": "float", "min": 0.6, "max": 0.75, "step": 0.05, "default": 0.6,
                     "prcp": "prcp_model_param（param_code='de_f'）【建议】"},
        "cr":       {"label": "交叉概率 CR", "type": "float", "min": 0.7, "max": 0.8, "step": 0.05, "default": 0.75,
                     "prcp": "prcp_model_param（param_code='de_cr'）【建议】"},
        "max_iter": {"label": "最大迭代代数", "type": "int", "min": 3, "max": 200, "default": 5,
                     "prcp": "prcp_model_param（param_code='de_max_iter'）【建议】"},
        "tol":      {"label": "收敛容差 tol（越小越接近跑满代数）", "type": "float", "min": 1e-9, "max": 0.01,
                     "step": 1e-6, "default": 1e-6,
                     "prcp": "prcp_model_param（param_code='de_tol'）【建议】"}},
    "jso": {
        "np":           {"label": "初始种群 NP", "type": "int", "min": 4, "max": 40, "default": 14,
                         "prcp": "prcp_model_param（param_code='jso_np'）【建议】"},
        "max_eval":     {"label": "最大评估次数（主停止条件）", "type": "int", "min": 20, "max": 500, "default": 120,
                         "prcp": "prcp_model_param（param_code='jso_max_eval'）【建议】"},
        "max_iter":     {"label": "最大代数（保护）", "type": "int", "min": 5, "max": 100, "default": 30,
                         "prcp": "prcp_model_param（param_code='jso_max_iter'）【建议】"},
        "p":            {"label": "current-to-pbest 比例 p", "type": "float", "min": 0.05, "max": 0.5, "step": 0.01,
                         "default": 0.11,
                         "prcp": "prcp_model_param（param_code='jso_p'）【建议】"},
        "h":            {"label": "F/CR 历史记忆容量 H", "type": "int", "min": 2, "max": 20, "default": 6,
                         "prcp": "prcp_model_param（param_code='jso_h'）【建议】"},
        "archive_rate": {"label": "外部存档倍率", "type": "float", "min": 0.5, "max": 3.0, "step": 0.1,
                         "default": 1.0,
                         "prcp": "prcp_model_param（param_code='jso_archive_rate'）【建议】"},
        "f0":           {"label": "初始 F（之后自适应）", "type": "float", "min": 0.1, "max": 1.0, "step": 0.05,
                         "default": 0.5,
                         "prcp": "prcp_model_param（param_code='jso_f0'）【建议】"},
        "cr0":          {"label": "初始 CR（之后自适应）", "type": "float", "min": 0.1, "max": 1.0, "step": 0.05,
                         "default": 0.5,
                         "prcp": "prcp_model_param（param_code='jso_cr0'）【建议】"},
        "min_np":       {"label": "种群收缩下限 min_np", "type": "int", "min": 4, "max": 20, "default": 4,
                         "prcp": "prcp_model_param（param_code='jso_min_np'）【建议】"},
        "warm_start":   {"label": "ACOR Top 解热启动(0关/1开)", "type": "int", "min": 0, "max": 1, "default": 1,
                         "prcp": "prcp_model_param（param_code='jso_warm_start'）【建议】"},
        "seed":         {"label": "随机种子", "type": "int", "min": 0, "max": 100000, "default": 42,
                         "prcp": "prcp_model_param（param_code='jso_seed'）【建议】"},
        "use_archive":  {"label": "外部存档开关(0关/1开)", "type": "int", "min": 0, "max": 1, "default": 1,
                         "prcp": "prcp_model_param（param_code='jso_use_archive'）【建议】"}},
    "slsqp": {
        "max_iter": {"label": "SLSQP 最大迭代", "type": "int", "min": 0, "max": 100, "default": 1,
                     "prcp": "prcp_model_param（param_code='slsqp_max_iter'）【建议】"},
        "ftol":     {"label": "SLSQP 收敛容差 ftol", "type": "float", "min": 1e-9, "max": 0.1,
                     "step": 1e-3, "default": 1e-3,
                     "prcp": "prcp_model_param（param_code='slsqp_ftol'）【建议】"},
        "top_n":    {"label": "粗筛起点数 Top-N", "type": "int", "min": 1, "max": 6, "default": 3,
                     "prcp": "prcp_model_param（param_code='slsqp_top_n'）【建议】"}},
    # --- EVE 通过线（决策中心 ⑤ 区唯一暴露的引擎前置参数） ---
    "engine_pre_params": {
        "eve_pass_threshold": {"label": "EVE 通过线 △EVE/Tier1 上限", "type": "float",
                               "min": 0.05, "max": 0.80, "step": 0.01, "default": 0.60,
                               "prcp": "prcp_metric_coefficient（metric_code='eve_pass_threshold'）【建议】"},
    },
}

# ---- 决策变量注入科目明细（parent=最近父级，items=子科目列表），供前端展示 ----
_DV_PARENT = {
    "treasury_ac":    "S010102010200",   # 2.1.2司库债券（LCR标黄父级）
    "treasury_fvoci": "S010102010200",   # 2.1.2司库债券
    "treasury_fvtpl": "S010102010200",   # 2.1.2司库债券
    "ib_money":       "S020102010000",   # 2.2.1同业负债（LCR标黄父级）
    "ib_repo":        "S020102010000",
    "ib_ncd":         "S020102010000",
    "ib_dep":         "S020102010000",
    "ib_bill":        "S020102010000",
    "cb_omo":         "S020102020000",   # 2.2.2央行借款（LCR标黄父级）
    "cb_mlf":         "S020102020000",
    "cb_struct":      "S020102020000",
    "cb_redisc":      "S020102020000",
}
for _key, _dv in CONFIG_SCHEMA["decision_vars"].items():
    _psid = _DV_PARENT.get(_key)
    if _psid and _psid in _S_NAME_MAP:
        _pi = _S_NAME_MAP[_psid]
        _dv["parent"] = {"sid": _psid, "name": _pi["name"], "leaf": _pi["leaf"]}
    _dv["items"] = [{"sid": _s, "name": _S_NAME_MAP.get(_s, {}).get("name", ""),
                     "leaf": _S_NAME_MAP.get(_s, {}).get("leaf", "")} for _s in DYNAMIC_MAP.get(_key, [])]
