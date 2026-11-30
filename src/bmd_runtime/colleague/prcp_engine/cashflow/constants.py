"""Constants needed by preserved HJM and common constraint formulas; no paper-bank tenor layout."""
from pathlib import Path
import torch
_SNB_CSV_NAME = "snb-data-rendopar-en-all_19880401-20250731.csv"
SNB_DATA_PATH: Path = (
    Path(__file__).resolve().parents[3].parent / "MarketData" / _SNB_CSV_NAME
)
SNB_CALIBRATION_START: str = "2005-01-01"   # Per paper Table 4
SNB_CALIBRATION_END: str = "2022-07-15"     # Per paper Table 4
RISK_WEIGHT_BOND: float = 0.10
RISK_WEIGHT_MORTGAGE: float = 0.35
RISK_WEIGHT_ENTERPRISE_LOAN: float = 1.00
LCR_THRESHOLD: float = 1.05              # paper Eq. 22a (105% with 5% buffer)
NSFR_THRESHOLD: float = 1.05             # paper Eq. 23a
CMR_THRESHOLD: float = 1.00              # paper Eq. 24a
E_OVER_RWA_THRESHOLD: float = 0.17       # paper Eq. 21a (17%, NOT 3% Basel III)
IRS_THRESHOLD: float = 0.085             # paper Eq. 25 (8.5%)
EYR_MIN_ANNUAL_MCHF: float = 6.0         # paper Eq. 26 (6 mCHF minimum annual return)
LAMBDA_LCR: float = 1.0
LAMBDA_NSFR: float = 0.2
LAMBDA_CMR: float = 1.0
LAMBDA_E_OVER_RWA: float = 2.5
LAMBDA_IRS: float = 2.0
LAMBDA_EYR: float = 0.002
LCR_HQLA_CASH_FACTOR: float = 0.71
LCR_HQLA_BOND_FACTOR: float = 0.89
LCR_NO_NMD_FACTOR: float = 0.176
LCR_NO_TERM_FACTOR: float = 0.130
LCR_NO_BORROWING_FACTOR: float = 0.010
