# -*- coding: utf-8 -*-
"""BMD 现金流公共组件（进程内、无子进程）。

设计要点：
- 进程内只缓存 T0 layout / runtime config / 情景行情 / policy state；
- 每个候选只 new 一个轻量 EngineSession（实测 create 0.05s、12 步 0.15s），
  不启动 BMD 子进程，也不为每个候选重新解析 T0/Excel；
- 算法与推理两条路径都调用同一个 `evaluate_*`，输出同一套 monthly / indicators /
  score / 37 行原始账户矩阵 + 资金缺口展示补行。

注意：BMD 的 prcp_engine 必须在 `run_bmd_12m` 的导入链里拿，不能从
`bmd_runtime.colleague.prcp_engine` 另起一个模块对象，否则 T0 兼容补丁不生效。
"""
from __future__ import annotations

import json
import logging
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

# 全项目统一只以 src.common_bmd.* 导入；这里补项目根路径，避免直接运行脚本时找不到 src 包。
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# run_bmd_12m 在导入时会把 colleague/src 放到 sys.path 首位，并导入 prcp_engine。
from src.bmd_runtime import run_bmd_12m as r  # noqa: E402

from .actions import (BUCKET_COUNT, BUCKET_LABELS, BUCKET_RANGES,
                      build_action_tensor, decision_accounts, t0_balance_yuan)
from .metrics import (build_monthly_metrics, derived_metrics, grade_of,
                      monthly_roe_cumulative_from_paths,
                      monthly_roe_from_paths, score_indicators)

DEFAULT_SCENARIOS: Tuple[int, ...] = (21, 16)
DEFAULT_HORIZON = 12
_FUNDING_CODE = "S020299000000"
_CASH_ACCOUNT_CODE = "S010103020100"
_EQUITY_CODE = "S030000000000"

# 65 桶唯一权威来源：colleague/prcp_alm/decision_buckets.py。
# 展示层/公共层仍保留同值常量，但启动时断言必须与引擎完全一致，避免各自维护后漂移。
def _assert_engine_contract() -> None:
    from prcp_alm.decision_buckets import (
        BUCKET_COUNT as ENGINE_COUNT,
        BUCKET_LABELS as ENGINE_LABELS,
        RANGES as ENGINE_RANGES,
    )
    if int(ENGINE_COUNT) != BUCKET_COUNT:
        raise RuntimeError("65 桶数量不一致：engine={} common={}".format(ENGINE_COUNT, BUCKET_COUNT))
    if tuple(ENGINE_LABELS) != tuple(BUCKET_LABELS):
        raise RuntimeError("65 桶标签与引擎 decision_buckets.py 不一致")
    if tuple(ENGINE_RANGES) != tuple(BUCKET_RANGES):
        raise RuntimeError("65 桶区间与引擎 decision_buckets.py 不一致")

    # 12 个月账户配置唯一人工维护源：bmd_runtime/config_accounts.json。
    # colleague/prcp_alm 的 accounts/cash_policy/roe_config 已统一指向该文件，
    # 不再保留 accounts_12m.json / config/accounts.json 副本。
    src = Path(__file__).resolve().parent.parent
    root_cfg = src / "bmd_runtime" / "config_accounts.json"
    if not root_cfg.is_file():
        raise RuntimeError("缺少唯一配置文件 bmd_runtime/config_accounts.json")
    root_obj = json.loads(root_cfg.read_text(encoding="utf-8"))
    if int(root_obj.get("horizon_months", 0)) != DEFAULT_HORIZON:
        raise RuntimeError(
            "config_accounts.json horizon_months={}，当前主链要求 {} 个月".format(
                root_obj.get("horizon_months"), DEFAULT_HORIZON))

    # 参数唯一人工维护源：根 data/engine_params_real.json；colleague 副本只做只读校验。
    root_path = src.parent / "data" / "engine_params_real.json"
    local_path = src / "bmd_runtime" / "colleague" / "prcp_rules" / "engine_params_real.json"
    if root_path.is_file() and local_path.is_file():
        root_params = json.loads(root_path.read_text(encoding="utf-8"))
        local_params = json.loads(local_path.read_text(encoding="utf-8"))
        if set(root_params) != set(local_params):
            raise RuntimeError(
                "engine_params_real.json key 不一致：root={} colleague={}".format(
                    len(root_params), len(local_params)))
        if root_params != local_params:
            raise RuntimeError(
                "engine_params_real.json 内容不一致；请只改根 data/ 文件，再同步 colleague 副本。")


def _f(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, torch.Tensor):
        return float(value.detach().double().mean().item())
    return float(value)


def _mean_f(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, torch.Tensor):
        return float(value.detach().double().mean().item())
    return float(value)


def _num(value: Any, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class BmdRuntime:
    """进程内 BMD 运行时。"""

    _layout_lock = threading.RLock()
    _layout_cache: Dict[str, Dict] = {}
    _compat_installed = False
    _contract_checked = False

    def __init__(self,
                 config_path: Optional[Path] = None,
                 t0_path: Optional[Path] = None,
                 market_path: Optional[Path] = None,
                 checkpoint_path: Optional[Path] = None,
                 scenarios: Optional[Sequence[int]] = None,
                 work_dir: Optional[Path] = None):
        src = Path(__file__).resolve().parent.parent
        root = src.parent
        self.config_path = Path(config_path or (src / "bmd_runtime" / "config_accounts.json")).resolve()
        self.t0_path = Path(t0_path or (src / "bmd_runtime" / "inference_data" / "t0_current" / "T0.xlsx")).resolve()
        self.market_path = Path(market_path or (src / "bmd_runtime" / "inference_data" / "hjm_5f_36m_50.pt")).resolve()
        self.checkpoint_path = Path(checkpoint_path or (root / "models" / "bmd" / "bmd_policy.pt")).resolve()
        self.work_dir = Path(work_dir or (root / "runtime" / "common_bmd")).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.scenarios = self._normalize_scenarios(scenarios)
        self._layout: Optional[Dict] = None
        self._runtime_config_path: Optional[Path] = None
        self._market_cache_path: Optional[Path] = None
        self._policy_state: Optional[Dict[str, torch.Tensor]] = None
        self._session: Optional[Any] = None
        self._cfg: Optional[Dict] = None
        if not BmdRuntime._contract_checked:
            _assert_engine_contract()
            BmdRuntime._contract_checked = True

    @staticmethod
    def _normalize_scenarios(scenarios: Optional[Sequence[int]]) -> Tuple[int, ...]:
        if scenarios is None:
            return DEFAULT_SCENARIOS
        values = tuple(int(v) for v in scenarios)
        if not values:
            raise ValueError("scenarios 不能为空")
        return values

    @property
    def cfg(self) -> Dict:
        if self._cfg is None:
            self._cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        return self._cfg

    @property
    def layout(self) -> Dict:
        with self._layout_lock:
            if self._layout is not None:
                return self._layout
            cache_key = "{}|{}|{}|{}".format(
                self.config_path, self.t0_path, self.market_path, DEFAULT_HORIZON)
            if cache_key in self._layout_cache:
                self._layout = self._layout_cache[cache_key]
                self._runtime_config_path = self.work_dir / "_accounts_bmd_12m_runtime.json"
                return self._layout

            runtime_cfg = dict(self.cfg)
            runtime_cfg["horizon_months"] = DEFAULT_HORIZON
            self._runtime_config_path = self.work_dir / "_accounts_bmd_12m_runtime.json"
            self._runtime_config_path.write_text(
                json.dumps(runtime_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            layout_path = self.work_dir / "_t0_layout_bmd_12m.json"
            self._layout = r.build_layout(
                self._runtime_config_path, self.t0_path, self.market_path, layout_path)
            self._layout_cache[cache_key] = self._layout
            if not BmdRuntime._compat_installed:
                # 必须只对 run_bmd_12m 导入链上的 EngineSession 打补丁。
                r.install_t0_month_compatibility(self._runtime_config_path)
                BmdRuntime._compat_installed = True
            return self._layout

    @property
    def runtime_config_path(self) -> Path:
        self.layout  # ensure
        return self._runtime_config_path

    def _market_file(self) -> Path:
        if self._market_cache_path is not None and self._market_cache_path.exists():
            return self._market_cache_path
        pack = torch.load(str(self.market_path), map_location="cpu")
        yields = (pack.get("yields") if isinstance(pack, dict) else pack)
        metadata = pack.get("metadata", {}) if isinstance(pack, dict) else {}
        if not isinstance(yields, torch.Tensor) or yields.ndim != 3:
            raise ValueError("BMD market pack 必须是 [scenario, month, tenor]")
        for index in self.scenarios:
            if index < 0 or index >= yields.shape[0]:
                raise ValueError("情景下标越界: {}".format(index))
        selected = yields[list(self.scenarios), :13]
        path = self.work_dir / ("_market_{}.pt".format(
            "_".join(str(i) for i in self.scenarios)))
        torch.save({"yields": selected, "metadata": metadata}, str(path))
        self._market_cache_path = path
        return path

    def close(self) -> None:
        if self._session is not None:
            try:
                self._session.close()
            except Exception:
                pass
            self._session = None

    def new_session(self):
        self.close()
        self._session = r.EngineSession.from_files(
            self.runtime_config_path,
            self.work_dir / "_t0_layout_bmd_12m.json",
            self._market_file(),
            scenario_count=len(self.scenarios),
            final_balance_sheet_path=None,
        )
        return self._session

    def _load_policy(self, session):
        if self._policy_state is None:
            state = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
            if not isinstance(state, dict):
                raise TypeError("BMD checkpoint 顶层必须是 dict")
            if session.horizon < 36:
                state = {
                    key: (value[:session.horizon]
                          if (key.startswith("allocation_logits.")
                              or (key.startswith("theta.") and value.ndim == 1
                                  and value.shape[0] > session.horizon))
                          else value)
                    for key, value in state.items()
                }
            self._policy_state = state
        policy = r.AccountBMD(session.engine.decision.books, session.horizon).double()
        policy.load_state_dict(self._policy_state, strict=True)
        policy.eval()
        return policy

    def evaluate_ratios(self, ratios: Sequence[float], options: Optional[Dict] = None) -> Dict:
        options = options or {}
        shape = options.get("monthly_shape") or None
        tensor, _ = build_action_tensor(
            ratios, self.layout, horizon=DEFAULT_HORIZON, monthly_shape=shape,
            scenario_count=len(self.scenarios))
        return self.evaluate_actions(tensor, options=options, ratios=ratios)

    def evaluate_policy(self, options: Optional[Dict] = None) -> Dict:
        self.layout
        session = self.new_session()
        try:
            policy = self._load_policy(session)
            monthly_actions: List[torch.Tensor] = []
            monthly_records: List[Dict] = []
            while not session.done:
                action = policy(session.engine.decision).detach().cpu() * 1e6
                step = session.step(action, include_balance_sheets=False,
                                    include_account_details=True)
                monthly_actions.append(action)
                monthly_records.append(self._month_record(session, step["result"]))
            return self._finalize(session, monthly_actions, monthly_records,
                                  options=options, ratios=None, policy="BMD")
        finally:
            self.close()

    def evaluate_actions(self, actions, options: Optional[Dict] = None,
                         ratios: Optional[Sequence[float]] = None) -> Dict:
        self.layout
        session = self.new_session()
        try:
            if isinstance(actions, torch.Tensor):
                action_tensor = actions
            else:
                action_tensor = torch.as_tensor(actions, dtype=torch.float64)
            monthly_actions: List[torch.Tensor] = []
            monthly_records: List[Dict] = []
            step_index = 0
            while not session.done:
                action = action_tensor[step_index].detach().cpu()
                if action.ndim == 2:
                    action = action.unsqueeze(0)
                step = session.step(action, include_balance_sheets=False,
                                    include_account_details=True)
                monthly_actions.append(action)
                monthly_records.append(self._month_record(session, step["result"]))
                step_index += 1
            return self._finalize(session, monthly_actions, monthly_records,
                                  options=options, ratios=ratios,
                                  policy="BMD_ACTION" if ratios is not None else "BMD")
        finally:
            self.close()

    def _month_record(self, session, result: Dict) -> Dict:
        result_key = result
        month_number = int(result_key["month"])
        raw_tensors = r.calculate_monthly_rollout_workbook_indicators(
            result_key,
            cash_account_code=session.cash_account_code,
            sides_by_code=self._sides_by_code(),
            market_curve=session.market[:, month_number, :],
            valuation_basis=self.cfg.get("valuation_basis"),
        )
        raw = {key: _mean_f(v) for key, v in raw_tensors.items()}
        post = result_key.get("post") or {}
        prev = result_key.get("prev") or {}
        return {
            "month": month_number,
            "cash_CNY": _mean_f(post.get("cash")),
            "assets_CNY": _mean_f(post.get("assets")),
            "liabilities_CNY": _mean_f(post.get("liabilities")),
            "equity_CNY": _mean_f(post.get("equity")),
            "equity_prev_CNY": _mean_f(prev.get("equity")),
            "equity_discounted_CNY": _mean_f(post.get("discounted_equity")),
            "equity_discounted_prev_CNY": _mean_f(prev.get("discounted_equity")),
            "dividend_CNY": _mean_f(result_key.get("dividend")),
            "indicators_raw": raw,
        }

    def _sides_by_code(self) -> Dict[str, str]:
        return {row["account_code"]: ("asset" if row.get("side") == "A" else "liab")
                for row in self.layout.get("accounts", [])}

    def _finalize(self, session, monthly_actions: List[torch.Tensor],
                  monthly_records: List[Dict], options: Optional[Dict],
                  ratios: Optional[Sequence[float]], policy: str) -> Dict:
        raw_result = session.engine.result
        cfg = self.cfg
        raw_indicators = r.calculate_rollout_workbook_indicators(
            raw_result,
            cash_account_code=session.cash_account_code,
            market_curve=session.market[:, session.horizon, :],
        )
        raw = {key: _mean_f(v) for key, v in raw_indicators.items()}
        roe_add_dividends = cfg.get("roe_add_dividends", False)
        roe_details = r.calculate_result_roe_details(
            raw_result, session.horizon, add_dividends=bool(roe_add_dividends))
        roe_tensor = roe_details.get("roe")
        annual_roe = _mean_f(roe_tensor[:, -1]) if roe_tensor is not None and roe_tensor.numel() else 0.0

        final = session._final_in_yuan(raw_result)
        balance = r.build_balance_matrix(session, self.layout, final)
        final_bs = r.build_final_bs(session, self.layout)
        actions = r.build_actions(session, monthly_actions, self.layout)

        # 指标补全：NIM/NII/久期（BMD 四指标保持同事规则值）
        curve = session.market[0, -1, :].detach().cpu().tolist() if session.market is not None else []
        derived = derived_metrics(
            balance.get("balance_matrix") or [],
            balance.get("account_codes") or [],
            final_bs,
            [float(v) * 100.0 for v in curve],
            months=session.horizon,
        )
        indicators = {
            "car": _num(raw.get("CAR")),
            "lcr": _num(raw.get("LCR")),
            "nsfr": _num(raw.get("NSFR")),
            "roe": float(annual_roe),
            "eve": _num(raw.get("EVE")) * 100.0,
            "nim": derived.get("nim"),
            "nii": derived.get("nii"),
            "duration_asset": derived.get("duration_asset"),
            "duration_liability": derived.get("duration_liability"),
            "duration_gap": derived.get("duration_gap"),
        }
        score, score_detail = score_indicators(indicators)
        grade = grade_of(score)
        monthly_roe_cum = monthly_roe_cumulative_from_paths(
            raw_result.get("equity_valuation_path"),
            raw_result.get("dividend_paths"),
            add_dividends=bool(roe_add_dividends))
        monthly_roe_return = monthly_roe_from_paths(
            raw_result.get("equity_valuation_path"),
            raw_result.get("dividend_paths"),
            add_dividends=bool(roe_add_dividends))
        monthly = build_monthly_metrics(
            monthly_records, annual_roe,
            derived.get("monthly_nii") or [], derived.get("monthly_nim") or [],
            monthly_roe=monthly_roe_cum,
            monthly_roe_return=monthly_roe_return,
            add_dividends=bool(roe_add_dividends))

        # 展示矩阵：BMD 原始 37 行 + 资金缺口补行（不进入指标）
        display = self._display_tables(session, balance, final_bs, final,
                                       monthly_actions, actions, ratios)
        engine_view = {
            "car": indicators["car"], "lcr": indicators["lcr"],
            "nsfr": indicators["nsfr"], "roe": indicators["roe"],
            "eve": indicators["eve"], "nim": indicators["nim"],
            "nii": indicators["nii"], "nim_detail": derived.get("nim_detail"),
            "duration_asset": indicators["duration_asset"],
            "duration_liability": indicators["duration_liability"],
            "duration_gap": indicators["duration_gap"],
            "raw_indicators": raw,
            "roe_source": "BMD calculate_periodic_roe_details(add_dividends={})".format(bool(roe_add_dividends)),
            "derived_source": "NIM/NII=nii_engine；久期=duration_engine；均为 BMD 余额/本金口径",
            "outputs": dict(indicators),
        }
        detail = {
            "real_engine": {
                "monthly": monthly,
                "monthly_actions": display["monthly_actions"],
                "monthly_shape": (options or {}).get("monthly_shape"),
            },
            "red_line": False,
            **score_detail,
        }
        return {
            "x": [float(v) for v in (ratios or [1.0] * 12)],
            "plan": {},
            "plan_table": display["plan_table"],
            "indicators": indicators,
            "score": float(score),
            "detail": detail,
            "grade": grade,
            "engine": engine_view,
            "monthly": monthly,
            "monthly_actions": display["monthly_actions"],
            # 三张展示矩阵只保留一套；64 是历史字段名，保留别名避免外部契约断裂。
            "matrix_12x64": display["action_matrix_12x65"],
            "matrix_12x65": display["action_matrix_12x65"],
            "matrix_12x64_cols": list(BUCKET_LABELS),
            "final_bs_matrix": display["final_bs_matrix"],
            "final_bs_matrix_cols": ["科目代码", "期末余额"] + list(BUCKET_LABELS),
            "cashflow_64_matrix": display["cashflow_65_matrix"],
            "cashflow_65_matrix": display["cashflow_65_matrix"],
            "cashflow_64_matrix_cols": list(BUCKET_LABELS),
            "balance_matrix_full": display["balance_matrix_full"],
            "balance_matrix_cols": ["M{}".format(i) for i in range(display["n_months"])],
            "n_months": display["n_months"],
            "account_codes": display["account_codes"],
            "account_names": display["account_names"],
            "account_sides": display["account_sides"],
            "equity_t0": display["equity_t0"],
            "equity_book_m12": display["equity_book_m12"],
            "equity_discounted_m12": display["equity_discounted_m12"],
            "policy": policy,
            "checkpoint": str(self.checkpoint_path) if policy == "BMD" else None,
            "horizon_months": session.horizon,
            "raw_indicators": raw,
            "roe_details": {
                "roe": annual_roe,
                "period_count": int(roe_details["roe"].shape[1]) if roe_tensor is not None else 0,
                "add_dividends": bool(roe_add_dividends),
                "components": self._jsonable({k: v for k, v in roe_details.items() if k != "roe"}),
            },
            "valuation_basis": final.get("valuation_basis") or cfg.get("valuation_basis"),
            "new_business_interest_rule": cfg.get("new_business_interest_rule"),
            "operating_cost_monthly_CNY": (cfg.get("operating_cost") or {}).get("monthly_total"),
            "t0_equity_CNY": display["equity_t0"] * 1e8,
            "final_equity_CNY": display["equity_book_m12"] * 1e8,
            "discounted_equity_CNY": display["equity_discounted_m12"] * 1e8,
            "final_assets_CNY": _f(final.get("assets_path")[0, -1]) if final.get("assets_path") is not None else 0.0,
            "final_liabilities_CNY": _f(final.get("liabilities_path")[0, -1]) if final.get("liabilities_path") is not None else 0.0,
            "final_cash_CNY": _f(final.get("cash_path")[0, -1]) if final.get("cash_path") is not None else 0.0,
            "discounted_equity_path_CNY": self._jsonable(final.get("equity_valuation_path")[0])
            if final.get("equity_valuation_path") is not None else [],
            "monthly_shape": (options or {}).get("monthly_shape"),
            "scenarios": list(self.scenarios),
            "note": "BMD 37 行原始账户 + 资金缺口展示补行；缺口不进入 BMD 指标与评分。",
        }

    def _display_tables(self, session, balance: Dict, final_bs: List[Dict],
                        final: Dict, monthly_actions: List[torch.Tensor],
                        actions: Dict,
                        ratios: Optional[Sequence[float]]) -> Dict:
        codes = list(balance.get("account_codes") or [])
        names = list(balance.get("account_names") or [])
        sides = list(balance.get("account_sides") or [])
        raw_rows = list(balance.get("balance_matrix") or [])
        raw_idx = {code: i for i, code in enumerate(codes)}

        # 账面权益路径：BMD build_balance_matrix 的 S03 行（equity_valuation_path）。
        # 期末表 S03 是 BMD 的折现权益，两个口径分开展示。
        book_path = raw_rows[raw_idx[_EQUITY_CODE]] if _EQUITY_CODE in raw_idx else [0.0] * 13
        if not isinstance(book_path, (list, tuple)) or len(book_path) < 13:
            book_path = [0.0] * 13

        display_codes, display_names, display_sides, display_rows = [], [], [], []
        for i, code in enumerate(codes):
            if code == _EQUITY_CODE:
                # 资金缺口只做展示补行，放在权益前；不参与任何 BMD 指标。
                display_codes.append(_FUNDING_CODE)
                display_names.append("资金缺口补足")
                display_sides.append("L")
                display_rows.append([0.0] * (session.horizon + 1))
            display_codes.append(code)
            display_names.append(names[i] if i < len(names) else code)
            display_sides.append(sides[i] if i < len(sides) else ("E" if code.startswith("S03") else ""))
            if code == _EQUITY_CODE:
                display_rows.append([float(v) for v in book_path[:session.horizon + 1]])
            else:
                display_rows.append(list(raw_rows[i]) if i < len(raw_rows) else [0.0] * (session.horizon + 1))
        if _FUNDING_CODE not in display_codes:
            display_codes.append(_FUNDING_CODE)
            display_names.append("资金缺口补足")
            display_sides.append("L")
            display_rows.append([0.0] * (session.horizon + 1))

        # 期末表：BMD 原始 37 行，权益用折现权益（与既有 final_bs_matrix 口径一致）。
        final_amounts = {str(row.get("account_code")): _num(row.get("amount")) for row in final_bs}
        final_cfs = {str(row.get("account_code")): list(row.get("remaining_total_cashflows_360") or [])
                     for row in final_bs}
        final_principals = {str(row.get("account_code")): list(row.get("remaining_principal_360") or [])
                            for row in final_bs}
        final_names = {str(row.get("account_code")): row.get("name") for row in final_bs}
        final_sides = {str(row.get("account_code")): row.get("side") for row in final_bs}
        # 期末表 S03 保留 BMD build_final_bs 的折现权益 7315 亿；不要用 final_equity 覆盖。
        final_rows = []
        for code in display_codes:
            if code == _EQUITY_CODE:
                amount = final_amounts.get(_EQUITY_CODE, 0.0)
                cf = [0.0] * 360
                principal = [0.0] * 360
            elif code == _FUNDING_CODE:
                amount, cf, principal = 0.0, [0.0] * 360, [0.0] * 360
            else:
                amount = final_amounts.get(code, 0.0)
                cf = final_cfs.get(code) or [0.0] * 360
                principal = final_principals.get(code) or [0.0] * 360
            final_rows.append({
                "account_code": code,
                "name": "资金缺口补足" if code == _FUNDING_CODE else
                        ("权益" if code == _EQUITY_CODE else final_names.get(code, code)),
                "side": "L" if code == _FUNDING_CODE else
                        ("E" if code == _EQUITY_CODE else final_sides.get(code, "")),
                "amount": amount,
                "remaining_total_cashflows_360": cf,
                "remaining_principal_360": principal,
            })

        def _aggregate_65(series: Sequence[float]) -> List[float]:
            vals = [float(v) for v in (series or [])]
            if len(vals) != 360:
                vals = vals + [0.0] * (360 - len(vals))
            out = []
            for start, end in BUCKET_RANGES:
                out.append(round(sum(vals[start:end]), 4))
            return out

        final_bs_matrix = []
        cashflow_65 = []
        for row in final_rows:
            final_bs_matrix.append([row["account_code"], round(row["amount"], 4)]
                                   + _aggregate_65(row["remaining_total_cashflows_360"]))
            cashflow_65.append(_aggregate_65(row["remaining_total_cashflows_360"]))

        # 月度动作：BMD build_actions 的累计矩阵 + 算法传入倍率时补 ratio。
        # DL 路径没有显式倍率，ratio 按旧口径补成“本月新增 / T0 余额”的月增率；
        # 同时两条路线都补 t0_balance_yi，前端才能显示“调整比例 / T0 余额”。
        monthly_action_rows = []
        ratio_by_code = {}
        if ratios is not None:
            codes_d = decision_accounts(self.layout)
            for i, code in enumerate(codes_d):
                if i < len(ratios):
                    ratio_by_code[code] = float(ratios[i])
        t0_yi_by_code = {}
        for i, code in enumerate(codes):
            if i < len(raw_rows) and raw_rows[i]:
                t0_yi_by_code[code] = float(raw_rows[i][0]) / 1e8
        for row in actions.get("monthly_actions", []):
            items = []
            for item in row.get("items", []):
                item = dict(item)
                code = item.get("account_code")
                t0_yi = t0_yi_by_code.get(code)
                item["t0_balance_yi"] = round(t0_yi, 4) if t0_yi is not None else 0.0
                if code in ratio_by_code:
                    item["ratio"] = round(ratio_by_code[code], 6)
                elif ratios is None:
                    monthly_inc = float(item.get("monthly_increment_yi") or 0.0)
                    item["ratio"] = round(monthly_inc / t0_yi, 6) if t0_yi else 0.0
                items.append(item)
            monthly_action_rows.append({"month": row.get("month"), "items": items})

        # 计划表：统一按 T0 + 12 个月累计动作计算“调整后规模”，不再另造一套 plan 口径。
        # ratio 仅算法路径有显式输入；DL 路径为 None，规模仍由实际动作矩阵给出。
        t0_assets = sum(float(a.get("balance") or 0.0) for a in self.layout.get("accounts", [])
                        if str(a.get("account_code", "")).startswith("S01"))
        t0_liabs = sum(float(a.get("balance") or 0.0) for a in self.layout.get("accounts", [])
                       if str(a.get("account_code", "")).startswith("S02"))
        t0_equity_yuan = t0_assets + float(self.layout.get("cash") or 0.0) - t0_liabs
        controlled = list(actions.get("controlled_accounts") or decision_accounts(self.layout))
        cumulative = actions.get("action_matrix_12x65_CNY") or []
        cumulative_by_code = {}
        for idx, code in enumerate(controlled):
            if idx < len(cumulative):
                cumulative_by_code[code] = sum(float(v) for v in cumulative[idx])
        plan_table = []
        try:
            from config import DYNAMIC_ITEMS, DYNAMIC_MAP
            for i, item in enumerate(DYNAMIC_ITEMS):
                code = item.get("account_code")
                if not code:
                    mapping = DYNAMIC_MAP.get(item["key"]) or [None]
                    code = mapping[0]
                if item.get("side") == "equity":
                    t0_yuan = t0_equity_yuan
                else:
                    t0_yuan = t0_balance_yuan(self.layout, code) if code else 0.0
                target_yuan = t0_yuan + cumulative_by_code.get(code, 0.0)
                ratio = None
                if ratios is not None and i < len(ratios):
                    ratio = float(ratios[i])
                plan_table.append({
                    "name": item["name"], "side": item["side"],
                    "ratio": round(ratio, 6) if ratio is not None else None,
                    "scale": round(target_yuan / 1e8, 4),
                    "t0_scale": round(t0_yuan / 1e8, 4),
                    "mode": "algorithm" if ratio is not None else "bmd",
                })
        except Exception:
            plan_table = []

        book_equity = float(book_path[-1]) if len(book_path) >= session.horizon + 1 else 0.0
        disc_equity = float(final_amounts.get(_EQUITY_CODE) or 0.0)
        return {
            "account_codes": display_codes,
            "account_names": display_names,
            "account_sides": display_sides,
            "balance_matrix_full": display_rows,
            "n_months": session.horizon + 1,
            "final_balance_sheet": final_rows,
            "final_bs_matrix": final_bs_matrix,
            "cashflow_65_matrix": cashflow_65,
            "monthly_actions": monthly_action_rows,
            "action_matrix_12x65": actions.get("action_matrix_12x65_CNY", []),
            "plan_table": plan_table,
            "equity_t0": round(t0_equity_yuan / 1e8, 2),
            "equity_book_m12": round(book_equity / 1e8, 2),
            "equity_discounted_m12": round(disc_equity / 1e8, 2),
        }

    @staticmethod
    def _jsonable(value: Any):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, dict):
            return {str(k): BmdRuntime._jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [BmdRuntime._jsonable(v) for v in value]
        if isinstance(value, float):
            return value if value == value and abs(value) != float("inf") else None
        return value


_SERVICES: Dict[Tuple[int, ...], BmdRuntime] = {}
_SERVICES_LOCK = threading.RLock()


def get_service(scenarios: Optional[Sequence[int]] = None) -> BmdRuntime:
    key = BmdRuntime._normalize_scenarios(scenarios)
    with _SERVICES_LOCK:
        if key not in _SERVICES:
            _SERVICES[key] = BmdRuntime(scenarios=key)
        return _SERVICES[key]
