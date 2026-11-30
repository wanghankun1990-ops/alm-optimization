"""Explicit T0 contract principal maturities, grouped by original tenor."""
import json
import math
from pathlib import Path

import torch

from .decision_buckets import BUCKET_COUNT,RANGES, bucket_totals


def original_bucket(month):
    if type(month) is not int or not 1 <= month <= 360:
        raise ValueError("Contract original_maturity_months must be in 1..360")
    return next(i for i, (start, end) in enumerate(RANGES) if start < month <= end)


def load_contract_provenance(path, layout, market):
    """Return [scenario, original 65, remaining 360] principal repayment grids.

    T0 account principal and total payment margins must agree with the supplied
    account table. No joint original/remaining distribution is inferred.
    """
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    if source.get("amount_unit") != "CNY" or source.get("as_of_date") != layout.get("as_of_date"):
        raise ValueError("T0 contract unit/date must match the account table")
    rows = layout["accounts"]
    codes = {row["account_code"] for row in rows}
    contracts = source.get("contracts")
    if not isinstance(contracts, list):
        raise ValueError("T0 contracts must be a list")
    principal = {code: market.new_zeros((BUCKET_COUNT, 360)) for code in codes}
    payments = {code: market.new_zeros(360) for code in codes}
    seen = set()
    for contract in contracts:
        if not isinstance(contract, dict):
            raise ValueError("Each T0 contract must be an object")
        code = contract.get("account_code")
        contract_id = contract.get("contract_id")
        if code not in codes or not isinstance(contract_id, str) or not contract_id or (code, contract_id) in seen:
            raise ValueError("Unknown account or duplicate/empty T0 contract ID")
        seen.add((code, contract_id))
        bucket = original_bucket(contract.get("original_maturity_months"))
        p = contract.get("principal_repayments")
        cf = contract.get("remaining_total_cashflows")
        if not isinstance(p, list) or not isinstance(cf, list) or len(p) != 360 or len(cf) != 360:
            raise ValueError("Each T0 contract needs 360 principal repayments and total payments")
        if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in p + cf):
            raise ValueError("T0 contract payments must be finite and nonnegative")
        principal[code][bucket] += market.new_tensor(p)
        payments[code] += market.new_tensor(cf)
    result = {}
    for row in rows:
        code = row["account_code"]
        expected_original = market.new_tensor(row["original_principal"])
        expected_payments = market.new_tensor(row["remaining_total_cashflows"])
        original_gap = (principal[code].sum(-1) - bucket_totals(expected_original)).abs()
        payment_gap = (payments[code] - expected_payments).abs()
        original_tol = 1e-4 + 1e-6 * bucket_totals(expected_original).abs()
        payment_tol = 1e-4 + 1e-6 * expected_payments.abs()
        if (original_gap > original_tol).any() or (payment_gap > payment_tol).any():
            raise ValueError("T0 contract margins do not match the account table: " + code)
        result[code] = (principal[code]/1e6).unsqueeze(0).expand(market.shape[0], -1, -1).clone()
    return result
