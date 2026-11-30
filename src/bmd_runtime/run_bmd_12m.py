# -*- coding: utf-8 -*-
"""BMD 12-month inference runner.

Runtime forked from the colleague's current engine:
  citideepalm-main/engine/src  ->  src/bmd_runtime/colleague
  citideepalm-main/inference/run_bmd.py -> this file

No local algorithm-engine classes are imported here.  Indicators and ROE are
calculated by the colleague modules; scoring is done in the main process.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
COLLEAGUE_SRC = HERE / "colleague"
if not COLLEAGUE_SRC.is_dir():
    raise FileNotFoundError("Colleague engine package not found: {}".format(COLLEAGUE_SRC))
sys.path[:1] = [str(COLLEAGUE_SRC)]

import torch
from prcp_engine import EngineSession
from prcp_alm.benchmarks import AccountBMD
from prcp_alm.workbook_layout import read_layout, load_grouped_inputs
from prcp_rules.account_indicator_module import (
    calculate_monthly_rollout_workbook_indicators,
    calculate_rollout_workbook_indicators,
    calculate_workbook_indicators,
    delta_eve_from_cashflows,
)
from prcp_rules.score_mapping import score_indicator
from prcp_alm.roe import calculate_periodic_roe_details
from prcp_alm.market_tenors import extend_market_tenors


def _f(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, torch.Tensor):
        value = value.detach().double().mean().item()
    return float(value)


def _mean_f(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, torch.Tensor):
        return float(value.detach().double().mean().item())
    return float(value)


def _jsonable(value: Any):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def calculate_result_roe_details(result: Dict, horizon_months: int, add_dividends: bool = False):
    """Adapt the colleague engine result to colleague prcp_alm.roe interface."""
    equity_path = result.get("equity_valuation_path")
    if equity_path is None:
        basis = result.get("valuation_basis")
        if basis is None:
            from prcp_alm.accounts import resolve_valuation_basis
            basis = resolve_valuation_basis()
        path_key = {
            "current_balance": "equity_balance_path",
            "p_i": "equity_p_i_path",
            "discounted_value": "equity_discounted_path",
        }[basis]
        equity_path = result.get(path_key, result.get("equity_path"))
    dividend_path = result["dividend_paths"]
    return calculate_periodic_roe_details(
        equity_path, dividend_path, horizon_months, add_dividends=add_dividends)






def build_layout(config_path: Path, t0_path: Path, market_path: Path, out_path: Path) -> Dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    codes = [item["account_code"] for item in config["accounts"]]
    layout = read_layout(str(t0_path), codes)
    market_pack = torch.load(str(market_path), map_location="cpu")
    market = market_pack.get("yields") if isinstance(market_pack, dict) else market_pack
    metadata = market_pack.get("metadata", {}) if isinstance(market_pack, dict) else {}
    if not isinstance(market, torch.Tensor) or market.ndim != 3 or market.shape[1] < 1:
        raise ValueError("Market pack must contain [scenario, month, tenor] yields")
    if metadata.get("currency") != "CNY" or metadata.get("units") != "annual_decimal_yield":
        raise ValueError("Market pack must declare CNY annual_decimal_yield")
    if metadata.get("initial_date") != layout.get("as_of_date"):
        raise ValueError("Market initial date does not match T0 date")
    from prcp_alm.decision_buckets import representative_tenor_months
    from prcp_alm.account_rules import account_interest_enabled
    curve = market[0, 0]
    tenors = representative_tenor_months(curve).tolist()
    if curve.numel() < max(tenors):
        raise ValueError("T0 market curve does not cover all representative tenors")
    spread_table = {}
    for account in layout.get("accounts", []):
        code = account["account_code"]
        rates = account.get("t0_rates_65")
        if not account_interest_enabled({"account_code": code}):
            spread_table[code] = [0.0] * 65
            continue
        if rates is None or len(rates) != 65:
            raise ValueError("Interest-bearing T0 account must provide 65 tenor rates for {}".format(code))
        spread_table[code] = [
            float(rates[i]) * 100.0 - float(curve[tenors[i] - 1]) for i in range(65)
        ]
    layout["t0_interest_spread_65"] = spread_table
    layout["source"] = {
        "t0_workbook": str(t0_path),
        "market_pack": str(market_path),
        "note": "Tenor spreads derived from T0 workbook rates and scenario-0 T0 market curve.",
    }
    out_path.write_text(json.dumps(layout, ensure_ascii=False, indent=2, default=_jsonable), encoding="utf-8")
    return layout


def install_t0_month_compatibility(config_path: Path) -> None:
    """Adapt T0 fields and terminal output for this runner without editing colleague sources."""
    import dataclasses

    original = EngineSession._month_in_yuan
    original_final_in_yuan = EngineSession._final_in_yuan
    session_module = EngineSession.from_files.__func__.__globals__
    session_module.setdefault("replace", dataclasses.replace)
    from prcp_alm import cash_policy
    cash_policy._CONFIG_PATH = Path(config_path).resolve()
    account_engine = session_module["AccountEngine"]
    original_run_account_engine = account_engine.run_account_engine

    def compatible_run_account_engine(engine, model_output):
        output = original_run_account_engine(engine, model_output)
        if engine.result is not None and engine.terminal_output is None:
            engine.terminal_output = output
        return output

    account_engine.run_account_engine = compatible_run_account_engine

    def compatible_final_in_yuan(cls, result):
        if result is not None and "account_discounted_paths" not in result:
            result = dict(result)
            result["account_discounted_paths"] = {}
        return original_final_in_yuan(result)

    EngineSession._final_in_yuan = classmethod(compatible_final_in_yuan)

    def compatible_month_in_yuan(month, include_account_details=True):
        if month is None:
            return None
        if all(key in month for key in ("p_i_assets", "p_i_liabilities", "p_i_equity")):
            return original(month, include_account_details)
        adjusted = dict(month)
        post = month.get("post") or {}
        for key in ("p_i_assets", "p_i_liabilities", "p_i_equity"):
            if key not in adjusted and key in post:
                adjusted[key] = post[key]
        return original(adjusted, include_account_details)

    EngineSession._month_in_yuan = staticmethod(compatible_month_in_yuan)




def build_actions(session: EngineSession, monthly: List[torch.Tensor], layout: Dict) -> Dict:
    account_names = {row["account_code"]: row.get("name") or row["account_code"]
                     for row in layout.get("accounts", [])}
    codes = list(session.decision_account_ids)
    rows = []
    monthly_increments = []
    cum = torch.zeros((len(codes), 65), dtype=torch.float64)
    for month, action in enumerate(monthly):
        a = action.detach().cpu().double().mean(dim=0)
        monthly_increments.append([round(_f(a[i].sum()), 2) for i in range(len(codes))])
        cum = cum + a
        rows.append({
            "month": month + 1,
            "items": [
                {"account_code": code,
                 "account_name": account_names.get(code, code),
                 "monthly_increment_yi": round(_f(a[i].sum()) / 1e8, 4),
                 "cum_increment_yi": round(_f(cum[i].sum()) / 1e8, 4)}
                for i, code in enumerate(codes)
            ],
        })
    return {
        "controlled_accounts": codes,
        "account_names": account_names,
        "monthly_actions": rows,
        "per_month_increment_CNY": monthly_increments,
        "action_matrix_12x65_CNY": cum.tolist(),
        "action_matrix_12x65_yi": (cum / 1e8).tolist(),
    }




def build_balance_matrix(session: EngineSession, layout: Dict, final: Dict) -> Dict:
    account_codes: List[str] = []
    account_names: List[str] = []
    account_sides: List[str] = []
    for row in layout.get("accounts", []):
        code = row["account_code"]
        account_codes.append(code)
        account_names.append(row.get("name") or code)
        account_sides.append(row.get("side") or ("A" if code.startswith("S01") else "L"))
    account_codes.append(session.cash_account_code)
    account_names.append("现金")
    account_sides.append("A")
    account_codes.append("S030000000000")
    account_names.append("权益")
    account_sides.append("E")

    rows: List[List[float]] = []
    for code in account_codes[:-2]:
        path = final.get("account_balance_paths", {}).get(code)
        if path is None:
            rows.append([0.0] * (session.horizon + 1))
        else:
            rows.append([_mean_f(path[:, i]) for i in range(session.horizon + 1)])
    cash_path = final.get("cash_path")
    rows.append([_mean_f(cash_path[:, i]) for i in range(session.horizon + 1)] if cash_path is not None
                else [0.0] * (session.horizon + 1))
    equity_path = final.get("equity_valuation_path")
    if equity_path is None:
        equity_path = final.get("equity_path")
    rows.append([_mean_f(equity_path[:, i]) for i in range(session.horizon + 1)] if equity_path is not None
                else [0.0] * (session.horizon + 1))
    return {
        "account_codes": account_codes,
        "account_names": account_names,
        "account_sides": account_sides,
        "balance_matrix": rows,
        "n_months": session.horizon + 1,
        "amount_unit": "CNY",
    }


def build_final_bs(session: EngineSession, layout: Dict) -> List[Dict]:
    terminal = session._month_in_yuan(session.engine.terminal_output, include_account_details=True)
    post = terminal["post"]
    rows: List[Dict] = []
    for row in layout.get("accounts", []):
        code = row["account_code"]
        amount = post["account_balance_paths"].get(code)
        cashflows = post.get("remaining_total_cashflows_360", {}).get(code)
        if cashflows is not None and hasattr(cashflows, "detach"):
            cashflows = cashflows.detach().cpu()
            if cashflows.ndim > 1:
                cashflows = cashflows.mean(dim=0)
            cashflows = cashflows.tolist()
        principal = post.get("remaining_principal_360", {}).get(code)
        if principal is not None and hasattr(principal, "detach"):
            principal = principal.detach().cpu()
            if principal.ndim > 1:
                principal = principal.mean(dim=0)
            principal = principal.tolist()
        rows.append({
            "account_code": code,
            "name": row.get("name") or code,
            "side": row.get("side") or ("A" if code.startswith("S01") else "L"),
            "amount": _f(amount),
            "remaining_total_cashflows_360": cashflows,
            "remaining_principal_360": principal,
        })
    rows.append({
        "account_code": session.cash_account_code,
        "name": "现金",
        "side": "A",
        "amount": _f(post.get("cash")),
        "remaining_total_cashflows_360": [0.0] * 360,
        "remaining_principal_360": [0.0] * 360,
    })
    rows.append({
        "account_code": "S030000000000",
        "name": "权益",
        "side": "E",
        "amount": _f(post.get("equity")),
        "remaining_total_cashflows_360": [0.0] * 360,
        "remaining_principal_360": [0.0] * 360,
    })
    return rows


def main() -> int:
    """薄封装：实际逻辑在 bmd_runtime.cli，直接调用 BmdRuntime。"""
    try:
        from bmd_runtime.cli import main as cli_main
    except ImportError:  # 直接运行 src/bmd_runtime/run_bmd_12m.py
        if str(HERE) not in sys.path:
            sys.path.insert(1, str(HERE))
        from cli import main as cli_main
    return cli_main()

if __name__ == "__main__":
    raise SystemExit(main())


