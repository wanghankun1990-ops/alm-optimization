# -*- coding: utf-8 -*-
"""BMD 12 月 CLI（薄封装）— 直接调用 BmdRuntime，不再复制 _finalize/_display_tables。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
ROOT = SRC.parent
for _p in (str(SRC), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.common_bmd.service import BmdRuntime  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BMD 12 个月推理（薄封装）")
    p.add_argument("--config", type=Path, default=HERE / "config_accounts.json")
    p.add_argument("--t0", type=Path,
                   default=HERE / "inference_data" / "t0_current" / "T0.xlsx")
    p.add_argument("--market", type=Path,
                   default=HERE / "inference_data" / "hjm_5f_36m_50.pt")
    p.add_argument("--checkpoint", type=Path,
                   default=ROOT / "models" / "bmd" / "bmd_policy.pt")
    p.add_argument("--scenario", type=int, default=None,
                   help="只跑一个情景号；缺省用 BmdRuntime 默认 (21,16)")
    p.add_argument("--zero-action", action="store_true",
                   help="不跑 policy，12 个月均按 1.0 倍率（零新增）")
    p.add_argument("--output-json", type=Path,
                   default=ROOT / "runtime" / "bmd_12m_result.json")
    return p


def main() -> int:
    args = _parser().parse_args()
    scenarios = [args.scenario] if args.scenario is not None else None
    runtime = BmdRuntime(
        config_path=args.config,
        t0_path=args.t0,
        market_path=args.market,
        checkpoint_path=args.checkpoint,
        scenarios=scenarios,
    )
    result = (runtime.evaluate_ratios([1.0] * 12)
              if args.zero_action else runtime.evaluate_policy())

    payload = dict(result)
    payload.update({
        "ok": True,
        "policy": "BMD_ZERO_ACTION" if args.zero_action else "BMD",
        "checkpoint": str(args.checkpoint),
        "scenario": args.scenario,
        "scenarios_used": list(runtime.scenarios),
        "config": str(args.config),
        "t0": str(args.t0),
        "market": str(args.market),
    })
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(BmdRuntime._jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8")

    ind = result.get("indicators") or {}
    print(json.dumps({
        "ok": True,
        "output": str(args.output_json),
        "t0_indicators": ind,
        "raw_indicators": result.get("raw_indicators", {}),
        "roe": ind.get("roe"),
        "monthly_actions": len(result.get("monthly_actions") or []),
    }, ensure_ascii=False))
    for key in ("LCR", "NSFR", "EVE", "CAR"):
        value = (result.get("raw_indicators") or {}).get(key)
        if value is not None:
            print("{}={:.6g}".format(key, float(value)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
