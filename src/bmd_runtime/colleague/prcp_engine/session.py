"""Convenience interface for advancing the ledger with external model outputs."""
import json
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from threading import RLock
import torch

from prcp_alm.cashflow_inputs import load_cashflow_inputs
from prcp_alm.ledger import AccountEngine
from prcp_alm.accounts import resolve_valuation_basis
from prcp_alm.decision_buckets import BUCKET_COUNT,bucket_totals
from prcp_alm.contract_provenance import load_contract_provenance
from prcp_rules._cache import read_json


@lru_cache(maxsize=2)
def _load_market_pack(path, mtime_ns, size):
    return torch.load(path, map_location="cpu")


_ACCOUNT_INPUT_CACHE = OrderedDict()
_ACCOUNT_INPUT_CACHE_LOCK = RLock()
_ACCOUNT_INPUT_CACHE_SIZE = 4


def _file_version(path):
    path=Path(path).resolve()
    stat=path.stat()
    return str(path),stat.st_mtime_ns,stat.st_size


def _load_account_inputs_cached(layout, configuration, market, cache_key):
    """Reuse immutable initial books; AccountEngine clones before rolling them."""
    with _ACCOUNT_INPUT_CACHE_LOCK:
        cached=_ACCOUNT_INPUT_CACHE.get(cache_key)
        if cached is not None:
            _ACCOUNT_INPUT_CACHE.move_to_end(cache_key)
            return cached
        loaded=load_cashflow_inputs(layout,configuration,market)
        _ACCOUNT_INPUT_CACHE[cache_key]=loaded
        while len(_ACCOUNT_INPUT_CACHE)>_ACCOUNT_INPUT_CACHE_SIZE:
            _ACCOUNT_INPUT_CACHE.popitem(last=False)
        return loaded


class EngineSession(object):
    """One rollout with preprocessed T0 and B/K decisions starting at month 1."""

    def __init__(self, engine, market, horizon, final_balance_sheet_path=None):
        self.engine = engine
        self.market = market
        self.horizon = horizon
        self.decision_account_ids = engine.decision_account_ids
        self.scenario_count = engine.batch_size
        self.t0_original_principal_weights_65 = engine.original_principal_weights_65
        self.initial_month_result = self._month_in_yuan(engine.initial_output, True)
        self.account_rows = None
        self.cash_account_code = None
        self.final_balance_sheet_path = (Path(final_balance_sheet_path)
                                         if final_balance_sheet_path is not None else None)
        if self.final_balance_sheet_path is not None and self.final_balance_sheet_path.suffix.lower() not in (".json", ".xlsx"):
            raise ValueError("Final balance sheet path must end in .json or .xlsx")

    @classmethod
    def from_files(cls, config_path, t0_path, market_path, scenario_count=None,
                   final_balance_sheet_path=None, t0_contracts_path=None,
                   scenario_index=None):
        market_path = Path(market_path).resolve()
        stat = market_path.stat()
        pack = _load_market_pack(str(market_path), stat.st_mtime_ns, stat.st_size)
        market = pack["yields"] if isinstance(pack, dict) else pack
        metadata = pack.get("metadata", {}) if isinstance(pack, dict) else {}
        return cls._from_market(config_path, t0_path, market, metadata,
                                scenario_count, final_balance_sheet_path, t0_contracts_path,
                                scenario_index)

    @classmethod
    def _from_market(cls, config_path, t0_path, market, metadata, scenario_count,
                     final_balance_sheet_path, t0_contracts_path=None, scenario_index=None):
        config_path = Path(config_path)
        t0_path = Path(t0_path)
        configuration = read_json(config_path)
        if t0_path.is_dir():
            from prcp_alm.workbook_layout import latest_t0_workbook,read_layout
            t0_path=latest_t0_workbook(
                t0_path,[row['account_code'] for row in configuration['accounts']])
            layout=read_layout(
                t0_path,[row['account_code'] for row in configuration['accounts']])
        elif t0_path.suffix.lower() == ".json":
            layout = read_json(t0_path)
        elif t0_path.suffix.lower() in (".xlsx", ".xlsm"):
            from prcp_alm.workbook_layout import read_layout
            layout = read_layout(t0_path,[row['account_code'] for row in configuration['accounts']])
        else:
            raise ValueError("T0 input must be .json, .xlsx or .xlsm")
        if metadata.get("currency") != "CNY" or metadata.get("units") != "annual_decimal_yield":
            raise ValueError("Market pack must declare CNY annual_decimal_yield")
        if metadata.get("initial_date") != layout.get("as_of_date"):
            raise ValueError("Market initial date does not match T0 date")
        horizon = configuration.get("horizon_months")
        if type(horizon) is not int or horizon < 1:
            raise ValueError("Positive horizon_months required in account configuration")
        if market.ndim != 3 or market.shape[1] < horizon + 1:
            raise ValueError("Market paths must cover configured horizon plus terminal settlement")
        if scenario_index is not None:
            if scenario_count is not None:
                raise ValueError("Specify scenario_index or scenario_count, not both")
            if type(scenario_index) is not int or not 0 <= scenario_index < market.shape[0]:
                raise ValueError("scenario_index must be within the available market scenarios")
            market = market[scenario_index:scenario_index + 1]
        elif scenario_count is not None:
            if type(scenario_count) is not int or scenario_count < 1 or scenario_count > market.shape[0]:
                raise ValueError("scenario_count must be within the available market scenarios")
            market = market[:scenario_count]
        torch.set_num_threads(1)
        market = market[:, :horizon + 1, :].double()
        input_key=(_file_version(config_path),_file_version(t0_path),
                   tuple(market.shape),market.dtype,str(market.device))
        books, cached_inputs = _load_account_inputs_cached(
            layout,configuration,market,input_key)
        # Optional contract provenance belongs to this session, not the cached
        # shared configuration dictionary.
        inputs=dict(cached_inputs)
        from prcp_alm.decision_buckets import original_bucket_weights
        fixed_weights={}
        for book in books:
            weights=original_bucket_weights(book.original_tenor_weights_65)
            if not torch.allclose(weights,weights[:1].expand_as(weights),atol=1e-8,rtol=1e-8):
                raise ValueError("T0 original-tenor proportions must be fixed across scenarios: "+book.spec.account_id)
            fixed_weights[book.spec.account_id]=weights[0].clone()
        inputs["original_principal_weights_65"]=fixed_weights
        if t0_contracts_path is not None:
            inputs["original_contract_principal"] = load_contract_provenance(
                t0_contracts_path, layout, market)
        inputs.setdefault("valuation_basis", resolve_valuation_basis(configuration))
        engine = AccountEngine(books, market, **inputs)
        session = cls(engine, market, horizon, final_balance_sheet_path)
        session.account_rows = tuple(row["account_code"] for row in layout["accounts"])
        session.cash_account_code = layout["cash_account_code"]
        return session

    @property
    def done(self):
        return self.engine.result is not None

    @staticmethod
    def _state_in_yuan(state):
        result = state.clone()
        result[..., :9] *= 1e6
        result[..., 10:] *= 1e6
        return result

    @staticmethod
    def _month_in_yuan(month, include_account_details=True):
        value = dict(month)
        for key in ("cash", "assets", "liabilities", "equity", "p_i_assets", "p_i_liabilities", "p_i_equity", "dividend"):
            value[key] = value[key] * 1e6
        value["movements"] = {key: amount * 1e6 for key, amount in month["movements"].items()}
        value["executed_actions"] = {
            code: {key: amount * 1e6 for key, amount in action.items()}
            for code, action in month["executed_actions"].items()}
        if include_account_details:
            value["account_snapshot"] = {
                code: {key: (amount * 1e6 if amount is not None else None)
                       for key, amount in row.items()}
                for code, row in month["account_snapshot"].items()}
        else:
            value.pop("account_snapshot", None)
        value["prev"] = {key: amount * 1e6 for key, amount in month["prev"].items()
                         if key in ("cash", "assets", "liabilities", "equity")}
        value["prev"]["account_balance_paths"] = {
            code: amount * 1e6 for code, amount in month["prev"]["account_balance_paths"].items()}
        value["prev"]["account_p_i_paths"] = {
            code: amount * 1e6 for code, amount in month["prev"]["account_p_i_paths"].items()}
        value["prev"]["account_discounted_paths"] = {
            code: amount * 1e6 for code, amount in month["prev"]["account_discounted_paths"].items()}
        for key in ("discounted_assets", "discounted_liabilities", "discounted_equity"):
            value["prev"][key] = month["prev"][key] * 1e6
        value["prev"]["p_i_assets"] = month["prev"]["p_i_assets"] * 1e6
        value["prev"]["p_i_liabilities"] = month["prev"]["p_i_liabilities"] * 1e6
        value["prev"]["p_i_equity"] = month["prev"]["p_i_equity"] * 1e6
        decision=month.get("decision")
        value["decision"]=(None if decision is None else {
            key:(decision[key]*1e6 if key in ("cash","assets","liabilities","equity",
                                               "p_i_assets","p_i_liabilities","p_i_equity",
                                               "discounted_assets","discounted_liabilities","discounted_equity") else
                 {code:amount*1e6 for code,amount in decision[key].items()})
            for key in ("cash","assets","liabilities","equity","p_i_assets","p_i_liabilities",
                        "p_i_equity","discounted_assets","discounted_liabilities","discounted_equity",
                        "account_balance_paths","account_p_i_paths","account_discounted_paths")})
        if include_account_details:
            for key in ("remaining_total_cashflows_360","remaining_principal_360","remaining_interest_360"):
                value["prev"][key] = {code: (amount * 1e6 if amount is not None else None)
                                      for code, amount in month["prev"][key].items()}
            if decision is not None:
                for key in ("remaining_total_cashflows_360","remaining_principal_360","remaining_interest_360"):
                    value["decision"][key]={code:(amount*1e6 if amount is not None else None)
                                             for code,amount in decision[key].items()}
        else:
            value["decision"]=None if decision is None else {
                key:value["decision"][key] for key in
                ("cash","assets","liabilities","equity","p_i_assets","p_i_liabilities","p_i_equity",
                 "discounted_assets","discounted_liabilities","discounted_equity",
                 "account_balance_paths","account_p_i_paths","account_discounted_paths")}
        value["post"] = {key: amount * 1e6 for key, amount in month["post"].items()
                         if key in ("cash", "assets", "liabilities", "equity")}
        value["post"]["account_balance_paths"] = {
            code: amount * 1e6 for code, amount in month["post"]["account_balance_paths"].items()}
        value["post"]["account_p_i_paths"] = {
            code: amount * 1e6 for code, amount in month["post"]["account_p_i_paths"].items()}
        for key in ("p_i_assets", "p_i_liabilities", "p_i_equity"):
            value["post"][key] = month["post"][key] * 1e6
        for key in ("discounted_assets", "discounted_liabilities", "discounted_equity"):
            value["post"][key] = month["post"][key] * 1e6
        value["post"]["account_discounted_paths"] = {
            code: amount * 1e6 for code, amount in month["post"]["account_discounted_paths"].items()}
        # The compact 65-bucket fields are part of the balance-sheet interface,
        # not the optional 360-month account-detail payload.
        value["post"]["remaining_cashflows_65"] = {
            code: amount * 1e6 for code, amount in month["post"]["remaining_cashflows_65"].items()}
        value["post"]["remaining_principal_65"] = {
            code: (amount * 1e6 if amount is not None else None)
            for code, amount in month["post"]["remaining_principal_65"].items()}
        value["post"]["remaining_interest_65"] = {
            code: (amount * 1e6 if amount is not None else None)
            for code, amount in month["post"]["remaining_interest_65"].items()}
        if include_account_details:
            value["post"]["cashflows_360"] = {
                code: amount * 1e6 for code, amount in month["post"]["cashflows_360"].items()}
            for key in ("remaining_total_cashflows_360","remaining_principal_360","remaining_interest_360"):
                source_key = ("cashflows_360" if key == "remaining_total_cashflows_360" and
                              key not in month["post"] else key)
                value["post"][key] = {code: (amount * 1e6 if amount is not None else None)
                                      for code, amount in month["post"][source_key].items()}
        return value

    def _balance_sheets_from_month(self, month):
        """Build compact 65-bucket monthly post-state tables."""
        post = month["post"]
        sheets = []
        for index in range(self.scenario_count):
            rows = []
            for code in self.account_rows:
                principal = post["remaining_principal_65"][code]
                interest = post["remaining_interest_65"][code]
                rows.append({"account_code": code,
                             "principal_65": (principal[index].tolist()
                                              if principal is not None else None),
                             "interest_65": (interest[index].tolist()
                                             if interest is not None else None),
                             "balance": post["account_balance_paths"][code][index].item()})
                rows[-1]["p_i"] = post["account_p_i_paths"][code][index].item()
                rows[-1]["discounted_value"] = post["account_discounted_paths"][code][index].item()
            cash = month["cash"][index].item()
            equity = month["equity"][index].item()
            equity_p_i = month["post"]["p_i_equity"][index].item()
            rows.append({"account_code": self.cash_account_code, "balance": cash, "p_i": cash,
                         "discounted_value": cash})
            rows[-1]["p_i"] = cash
            rows.append({"account_code": "S030000000000", "balance": equity,
                         "p_i": equity_p_i,
                         "discounted_value": post["discounted_equity"][index].item()})
            sheets.append({"month": month["month"], "scenario_index": index,
                           "amount_unit": "CNY",
                           "valuation": "principal_plus_remaining_interest_with_discounted_value_column",
                           "rows": rows, "cash": cash, "equity": equity,
                           "assets": month["assets"][index].item(),
                           "liabilities": month["liabilities"][index].item(),
                           "assets_p_i": month["post"]["p_i_assets"][index].item(),
                           "liabilities_p_i": month["post"]["p_i_liabilities"][index].item(),
                           "equity_p_i": equity_p_i,
                           "discounted_assets": post["discounted_assets"][index].item(),
                           "discounted_liabilities": post["discounted_liabilities"][index].item(),
                           "discounted_equity": post["discounted_equity"][index].item()})
        return sheets

    @classmethod
    def _final_in_yuan(cls, result):
        value = dict(result)
        for key in ("cash_path", "assets_path", "liabilities_path", "equity_path",
                    "cash_residual_path", "initial_equity", "initial_assets",
                    "final_equity", "dividend_paths"):
            value[key] = result[key] * 1e6
        for key in ("assets_p_i_path", "liabilities_p_i_path", "equity_p_i_path",
                    "equity_balance_path", "assets_discounted_path", "liabilities_discounted_path",
                    "equity_discounted_path", "equity_valuation_path"):
            value[key] = result[key] * 1e6
        for key in ("account_balance_paths", "account_p_i_paths", "account_principal_paths",
                    "account_interest_paths", "account_t0_receipts_paths",
                    "account_rollover_paths"):
            value[key] = {code: amount * 1e6 for code, amount in result[key].items()}
        value['account_discounted_paths'] = {code: amount * 1e6
            for code, amount in result['account_discounted_paths'].items()}
        for key in ("initial_equity", "initial_assets", "final_equity"):
            value[key] = result[key] * 1e6
        value["t0_original_principal_weights_65"] = {code: amount for code, amount in result["t0_original_principal_weights_65"].items()}
        original = result["terminal_original_principal_65"]
        value["terminal_original_principal_65"] = (
            {code: amount * 1e6 for code, amount in original.items()}
            if original is not None else None)
        value["terminal_books"] = [replace(book, principal=book.principal * 1e6,
            cashflows=book.cashflows * 1e6, balance=book.balance * 1e6,
            interest_plan=book.interest_plan * 1e6 if book.interest_plan is not None else None)
            for book in result["terminal_books"]]
        value["state12_path"] = cls._state_in_yuan(result["state12_path"])
        value["movements"] = [{key: amount * 1e6 for key, amount in month.items()}
                              for month in result["movements"]]
        value["actions"] = [{code: {key: amount * 1e6 for key, amount in action.items()}
                             for code, action in month.items()} for month in result["actions"]]
        value["dividend_config"] = dict(result["dividend_config"])
        for key in ("profit_threshold", "minimum_cash_retained"):
            if key in value["dividend_config"]:
                value["dividend_config"][key] *= 1e6
        return value

    def observation(self):
        """Return the tensors needed for the caller's own model inference."""
        decision = self.engine.decision
        if decision is None:
            raise ValueError("Rollout is complete; there is no next decision observation")
        accounts = {}
        for book in decision.books:
            accounts[book.spec.account_id] = {
                "group": book.spec.group,
                "cashflows": book.cashflows * 1e6,
                "principal": book.principal * 1e6,
                "remaining_total_cashflows_360": book.cashflows * 1e6,
            }
        result = {
            "month": decision.month,
            "horizon_months": decision.horizon,
            "decision_account_ids": self.decision_account_ids,
            "state12": self._state_in_yuan(decision.state12),
            # Portfolio state and constraints use every T0 account, while
            # paper actions are issued only for the 12 configured B/K leaves.
            "cash": decision.state12[:, 0] * 1e6,
            "equity": decision.state12[:, 5] * 1e6,
            "yield_curve": decision.curve,
            "initial_assets": decision.initial_assets * 1e6,
            "settled_model_cashflows": ({code: amount * 1e6 for code, amount in
                                          decision.settled_model_cashflows.items()}
                                         if decision.settled_model_cashflows is not None else None),
            "accounts": accounts,
        }
        return result

    def step(self, model_output, *, include_balance_sheets=True,
             include_account_details=True):
        """Apply one external action tensor shaped [scenarios, 12, 65]."""
        if self.done:
            raise ValueError("Rollout is already complete")
        action = torch.as_tensor(model_output, dtype=self.engine.ref.dtype,
                                 device=self.engine.ref.device) / 1e6
        current = self.engine.run_account_engine(action)
        monthly_result = self._month_in_yuan(current, include_account_details)
        result = {"result": monthly_result, "done": self.done}
        if include_balance_sheets:
            result["monthly_balance_sheets"] = self._balance_sheets_from_month(monthly_result)
        if self.done:
            terminal = self._month_in_yuan(self.engine.terminal_output)
            result["terminal_settlement"] = terminal
            result["final_result"] = self._final_in_yuan(self.engine.result)
            result["period_end_balance_sheets"] = self._balance_sheets_from_month(terminal)
            if self.final_balance_sheet_path is not None:
                self.final_balance_sheet_path.parent.mkdir(parents=True, exist_ok=True)
                if self.final_balance_sheet_path.suffix.lower() == ".json":
                    self.final_balance_sheet_path.write_text(
                        json.dumps(result["period_end_balance_sheets"], ensure_ascii=False, indent=2),
                        encoding="utf-8")
                elif self.final_balance_sheet_path.suffix.lower() == ".xlsx":
                    self._save_balance_sheet_excel(result["period_end_balance_sheets"])
                else:
                    raise ValueError("Final balance sheet path must end in .json or .xlsx")
        else:
            result["next_observation"] = self.observation()
        return result

    def _save_balance_sheet_excel(self, sheets):
        from openpyxl import Workbook
        workbook = Workbook()
        workbook.remove(workbook.active)
        for sheet in sheets:
            tab = workbook.create_sheet("情景{}".format(sheet["scenario_index"] + 1))
            header = (["月份", "账户册编码"] +
                      ["principal_{}".format(i) for i in range(1, 66)] +
                      ["interest_{}".format(i) for i in range(1, 66)] +
                      ["balance", "p_i", "discounted_value"])
            tab.append(["金额单位：人民币元；时点=月末post；本金、利息按65档汇总；discounted_value为逐账户按65桶国债曲线折现值"])
            tab.append(header)
            for row in sheet["rows"]:
                principal = row.get("principal_65") or [None] * 65
                interest = row.get("interest_65") or [None] * 65
                tab.append([sheet["month"], row["account_code"]] + principal + interest +
                           [row.get("balance"), row.get("p_i"), row.get("discounted_value")])
        workbook.save(str(self.final_balance_sheet_path))
        workbook.close()

    def close(self):
        if not self.done:
            self.engine.close()

    def balance_sheet(self, scenario_index=0):
        """Return the final leaf-account balance sheet after rollout completion.

        Account balance preserves the principal balance; p_i reports principal
        plus remaining contractual interest. Total cashflows
        and interest plans are reported separately. Cash and equity are scalar.
        """
        if not self.done:
            raise ValueError("Complete all monthly decisions before reading the balance sheet")
        if type(scenario_index) is not int or not 0 <= scenario_index < self.scenario_count:
            raise ValueError("scenario_index is outside the available scenarios")
        terminal = self._month_in_yuan(self.engine.terminal_output)
        return self._balance_sheets_from_month(terminal)[scenario_index]
