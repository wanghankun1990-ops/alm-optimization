"""Shared ROE convention configuration for engine and model evaluation."""
import json
from pathlib import Path


def load_roe_config(path=None):
    """Load the engine-wide ROE dividend convention from accounts.json."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / 'config_accounts.json'
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    add_dividends = config.get('roe_add_dividends')
    if type(add_dividends) is not bool:
        raise ValueError('config_accounts.json must define boolean roe_add_dividends')
    return add_dividends
