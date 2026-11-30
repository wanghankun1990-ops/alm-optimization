"""中信银行评分引擎 (Scoring Engine)

字段命名严格对齐 prcp-java 实体:
- KpiScheme (prcp_kpi_scheme)
- KpiDefinition (prcp_kpi_definition)
- KpiScoreRule (prcp_kpi_score_rule)
- KpiScoreSegment (prcp_kpi_score_segment)
- KpiValue (prcp_kpi_value)

算法:
1. 单指标评分 (score_indicator): 按 seg_order 升序遍历, 找首个 min_value <= value <= max_value 的段
2. 多指标加权 (score_all): total = Σ(score×weight) / Σ(weight)，四指标 Σweight 归一 → 500 分制

本次上线: LCR/NSFR/CAR/ROE 4 指标 × 23 档，权重沿用原 LCR 20.25% / NSFR 16.46% / CAR 32.91% / ROE 15.19%，
去掉 EVE 后由 score_all 自动按 Σweight 归一。
EVE 由 common_bmd / colleague 引擎计算并展示，但不进入本评分引擎。
"""

from dataclasses import dataclass
from typing import List, Dict, Optional
import numpy as np

from .scoring_v143_data import SEGMENTS_V143, WEIGHTS_V143


# ===================== 1. prcp 实体数据类 =====================
@dataclass
class KpiScheme:
    """指标方案 (prcp_kpdi_scheme)"""
    scheme_code: str
    scheme_name: str
    description: str = ""
    kpi_count: int = 0
    status: str = "ACTIVE"
    # 审计字段 (可选)
    id: Optional[int] = None
    created_by: Optional[int] = None
    updated_by: Optional[int] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    is_deleted: int = 0


@dataclass
class KpiDefinition:
    """指标定义 (prcp_kpi_definition)"""
    kpi_code: str
    kpi_name: str
    scheme_id: Optional[int] = None
    indicator_type: int = 1  # 1=公式 2=函数
    formula: str = ""
    script_path: str = ""
    script_name: str = ""
    calc_unit: str = ""
    formula_desc: str = ""
    threshold_min: Optional[float] = None
    threshold_max: Optional[float] = None
    status: str = "ACTIVE"
    # 审计字段
    id: Optional[int] = None
    is_deleted: int = 0


@dataclass
class KpiScoreRule:
    """评分规则 (prcp_kpi_score_rule)"""
    scheme_id: int
    kpi_id: int
    rule_name: str
    calc_method: str = "INTERVAL"  # INTERVAL / LINEAR / STEP
    total_score: float = 500.0
    higher_is_better: int = 1  # 1=越高越好 / 0=越低越好
    weight: float = 1.0  # v14.3 四指标权重
    description: str = ""
    status: str = "ACTIVE"
    id: Optional[int] = None
    is_deleted: int = 0


@dataclass
class KpiScoreSegment:
    """评分段位 (prcp_kpi_score_segment)"""
    rule_id: int
    seg_order: int
    min_value: float
    max_value: float
    min_score: float
    max_score: float
    segment_desc: str = ""
    id: Optional[int] = None
    is_deleted: int = 0


@dataclass
class KpiValue:
    """指标值 (prcp_kpi_value)"""
    kpi_id: int
    data_date: str
    current_value: float
    version: str = ""
    prev_value: Optional[float] = None
    prev_year_value: Optional[float] = None
    calc_source: str = ""
    calc_log: str = ""
    score: Optional[float] = None
    id: Optional[int] = None
    is_deleted: int = 0


# ===================== 2. 评分引擎 =====================
class ScoringEngine:
    """中信银行评分引擎

    Attributes:
        scheme: KpiScheme
        definitions: dict[kpi_code, KpiDefinition]
        rules: dict[kpi_code, KpiScoreRule]
        segments: dict[kpi_code, list[KpiScoreSegment]] (按 seg_order 升序)

    本次上线配置 (LCR/NSFR/CAR/ROE；EVE 计算不评分) 通过 DEFAULT_* 类属性预置.
    也可以通过 __init__ 传入自定义 prcp 配置覆盖.
    """

    # ==================== 默认配置 (本次上线) =====================
    DEFAULT_SCHEME = KpiScheme(
        scheme_code="BANK_SCORE_2025_V143",
        scheme_name="中信银行 2025 年度评分方案 v14.3",
        description="LCR/NSFR/CAR/ROE 4 指标 23 档加权（去 EVE；权重按 Σweight 自动归一，CAR 含原 CET1 权重）",
        kpi_count=4,
        status="ACTIVE",
    )

    DEFAULT_DEFINITIONS = {
        "LCR": KpiDefinition(kpi_code="LCR", kpi_name="流动性覆盖率", calc_unit="%",
                             threshold_min=1.20, threshold_max=2.50),
        "NSFR": KpiDefinition(kpi_code="NSFR", kpi_name="净稳定资金比例", calc_unit="%",
                              threshold_min=1.00, threshold_max=1.20),
        "CAR": KpiDefinition(kpi_code="CAR", kpi_name="资本充足率", calc_unit="%",
                             threshold_min=0.11, threshold_max=0.16),
        "ROE": KpiDefinition(kpi_code="ROE", kpi_name="净资产收益率", calc_unit="%",
                             threshold_min=0.06, threshold_max=0.15),
    }

    DEFAULT_RULES = {
        "LCR": KpiScoreRule(scheme_id=1, kpi_id=1, rule_name="LCR 评分规则",
                            higher_is_better=1, weight=WEIGHTS_V143["LCR"], total_score=500,
                            description="LCR 监管底线 120%"),
        "NSFR": KpiScoreRule(scheme_id=1, kpi_id=2, rule_name="NSFR 评分规则",
                             higher_is_better=1, weight=WEIGHTS_V143["NSFR"], total_score=500,
                             description="NSFR 监管 100%"),
        "CAR": KpiScoreRule(scheme_id=1, kpi_id=4, rule_name="CAR 评分规则",
                            higher_is_better=1, weight=WEIGHTS_V143["CAR"], total_score=500,
                            description="CAR 监管 11%、峰值 13%（已并入原 CET1 权重）"),
        "ROE": KpiScoreRule(scheme_id=1, kpi_id=5, rule_name="ROE 评分规则",
                            higher_is_better=1, weight=WEIGHTS_V143["ROE"], total_score=500,
                            description="ROE 硬约束 6%"),
    }

    # v14.3 四指标 × 23 档，数据由 评分标准_v14.3_EVE区间重设.xlsx 自动生成为 scoring_v143_data.py
    DEFAULT_SEGMENTS = {
        code: [KpiScoreSegment(rule_id + 1, idx + 1, m, M, ms, Ms, d)
               for idx, (m, M, ms, Ms, d) in enumerate(rows)]
        for rule_id, (code, rows) in enumerate(SEGMENTS_V143.items())
        if code in ("LCR", "NSFR", "CAR", "ROE")
    }

    # ===================== 3. 初始化 =====================
    def __init__(
        self,
        scheme: KpiScheme = None,
        definitions: Dict[str, KpiDefinition] = None,
        rules: Dict[str, KpiScoreRule] = None,
        segments: Dict[str, List[KpiScoreSegment]] = None,
    ):
        """初始化评分引擎

        所有参数可选, 默认使用本次上线的 4 指标配置 (LCR/NSFR/CAR/ROE；EVE 计算不评分).
        """
        self.scheme = scheme or self.DEFAULT_SCHEME
        self.definitions = definitions or self.DEFAULT_DEFINITIONS
        self.rules = rules or self.DEFAULT_RULES
        # 分段按 seg_order 升序排序
        raw_segments = segments or self.DEFAULT_SEGMENTS
        self.segments = {
            code: sorted(segs, key=lambda s: s.seg_order)
            for code, segs in raw_segments.items()
        }

    # ===================== 4. 单指标评分 =====================
    def score_indicator(self, kpi_code: str, current_value: float) -> Dict:
        """单指标评分

        Args:
            kpi_code: 指标编码 (如 "LCR")
            current_value: 实测值

        Returns:
            dict: {
                'kpi_code', 'kpi_name',
                'current_value', 'score', 'seg_order', 'segment_desc',
                'higher_is_better', 'rule_name'
            }

        Raises:
            KeyError: kpi_code 不存在
            ValueError: 未找到匹配段位
        """
        if kpi_code not in self.definitions:
            raise KeyError(f"指标代码 {kpi_code} 不存在 (可用: {list(self.definitions.keys())})")

        definition = self.definitions[kpi_code]
        rule = self.rules[kpi_code]
        segs = self.segments[kpi_code]

        # 边界检查
        first_seg = segs[0]
        last_seg = segs[-1]
        # higher_is_better=1 (越高越好): 段位按 score 升序 (红线→安全)
        #   - 低于 first.min_value → 红线段
        #   - 高于 last.max_value → 极度过剩 (last_seg)
        #print("Current value:", current_value)
        #print("first seg min_val:",first_seg.min_value)
        #print("last seg max_value: ",last_seg.max_value)
        if rule.higher_is_better == 1:
            if current_value < first_seg.min_value:
                return {
                    "kpi_code": kpi_code,
                    "kpi_name": definition.kpi_name,
                    "current_value": current_value,
                    "score": 0,
                    "seg_order": first_seg.seg_order,
                    "segment_desc": first_seg.segment_desc,
                    "higher_is_better": rule.higher_is_better,
                    "rule_name": rule.rule_name,
                }
            if current_value > last_seg.max_value:
                return {
                    "kpi_code": kpi_code,
                    "kpi_name": definition.kpi_name,
                    "current_value": current_value,
                    "score": 0,
                    "seg_order": last_seg.seg_order,
                    "segment_desc": last_seg.segment_desc,
                    "higher_is_better": rule.higher_is_better,
                    "rule_name": rule.rule_name,
                }
            # if current_value > last_seg.max_value:
            #     return self._build_result(kpi_code, definition, rule, last_seg, current_value)
        # higher_is_better=0 (越低越好): 段位按 score 升序 (红线→安全), min_value 降序
        #   - 高于 first.max_value → 红线段
        #   - 低于 last.min_value → 极低 (last_seg)
        else:
             if current_value > first_seg.max_value:
                 return {
                     "kpi_code": kpi_code,
                     "kpi_name": definition.kpi_name,
                     "current_value": current_value,
                     "score": 0,
                     "seg_order": first_seg.seg_order,
                     "segment_desc": first_seg.segment_desc,
                     "higher_is_better": rule.higher_is_better,
                     "rule_name": rule.rule_name,
                 }
        #         return self._build_result(kpi_code, definition, rule, first_seg, current_value)
             if current_value < last_seg.min_value:
                 return {
                     "kpi_code": kpi_code,
                     "kpi_name": definition.kpi_name,
                     "current_value": current_value,
                     "score": 0,
                     "seg_order": last_seg.seg_order,
                     "segment_desc": last_seg.segment_desc,
                     "higher_is_better": rule.higher_is_better,
                     "rule_name": rule.rule_name,
                 }
        #         return self._build_result(kpi_code, definition, rule, last_seg, current_value)

        # 按 seg_order 升序遍历, 找首个满足区间的段位
        for seg in segs:
            if seg.min_value <= current_value <= seg.max_value:
                return self._build_result(kpi_code, definition, rule, seg, current_value)

        raise ValueError(
            f"指标 {kpi_code} 值 {current_value} 不在任何段位区间内"
        )

    def interpolate(self, min_value, max_value, min_score, max_score, current_value):
        value_l = []
        value_l.append(min_value)
        value_l.append(max_value)
        score_l = []
        score_l.append(min_score)
        score_l.append(max_score)

        current_score = np.interp(current_value, value_l, score_l)
        return round(current_score,4)

    def _build_result(
        self,
        kpi_code: str,
        definition: KpiDefinition,
        rule: KpiScoreRule,
        segment: KpiScoreSegment,
        current_value: float,
    ) -> Dict:
        """构造评分结果 dict"""
        return {
            "kpi_code": kpi_code,
            "kpi_name": definition.kpi_name,
            "current_value": current_value,
            "score": self.interpolate(segment.min_value, segment.max_value, segment.min_score, segment.max_score, current_value),
            "seg_order": segment.seg_order,
            "segment_desc": segment.segment_desc,
            "higher_is_better": rule.higher_is_better,
            "rule_name": rule.rule_name,
        }

    # ===================== 5. 多指标求和 (只求和, 不评级) =====================
    def score_all(self, kpi_values: Dict[str, float]) -> Dict:
        """批量评分 (v14.3 四指标加权：LCR/NSFR/CAR/ROE)

        Args:
            kpi_values: {kpi_code: current_value, ...}
                      例: {"LCR": 1.4729, "NSFR": 1.0452, ...}

        Returns:
            dict: {
                'total_score': 总分,
                'kpi_count': 实际评分指标数,
                'details': [单指标结果列表],
                'missing': [缺失的指标代码列表],"
            }
        """
        results = []
        missing = []
        for kpi_code in self.definitions.keys():
            if kpi_code not in kpi_values:
                missing.append(kpi_code)
                continue
            try:
                result = self.score_indicator(kpi_code, kpi_values[kpi_code])
                results.append(result)
               # print("result:",result["score"])
            except ValueError as e:
                # 找不到匹配段位 - 记 0 分
                results.append({
                    "kpi_code": kpi_code,
                    "kpi_name": self.definitions[kpi_code].kpi_name,
                    "current_value": kpi_values[kpi_code],
                    "score": 0,
                    "seg_order": 0,
                    "segment_desc": "无匹配段位",
                    "higher_is_better": self.rules[kpi_code].higher_is_better,
                    "rule_name": self.rules[kpi_code].rule_name,
                    "warning": str(e),
                })

        # v14.3 四指标加权：weight 展示为归一化值（合计 100%），total = Σ(score×w_raw)/Σw_raw
        weights = []
        for r in results:
            rule = self.rules.get(r["kpi_code"])
            weights.append((r, float(getattr(rule, "weight", 1.0)) if rule else 1.0))
        present_w = sum(w for _, w in weights)
        wsum = sum(float(r["score"]) * w for r, w in weights)
        for r, wv in weights:
            r["weight"] = round(wv / present_w, 6) if present_w else 0.0
            r["weight_raw"] = wv
            r["weighted_score"] = round(float(r["score"]) * wv / present_w, 4) if present_w else 0.0
        total_score = round(wsum / present_w, 4) if present_w > 0 else 0.0
        return {
            "scheme_code": self.scheme.scheme_code,
            "scheme_name": self.scheme.scheme_name,
            "data_date": None,  # 由调用方传入
            "total_score": total_score,
            "weight_sum": round(present_w, 4),
            "kpi_count": len(results),
            "details": results,
            "missing": missing,
        }

    # ===================== 6. KpiValue 回写 =====================
    def build_kpi_values(
        self,
        current_values: Dict[str, float],
        data_date: str = "",
        version: str = "",
    ) -> List[KpiValue]:
        """构造 KpiValue 列表 (评分后的指标值, 可写回数据库)

        Args:
            current_values: {kpi_code: value}
            data_date: 数据日期 (如 "2025-12-31")
            version: 方案版本 (如 "BANK_SCORE_2025_V1")

        Returns:
            list[KpiValue]: 可写回 prcp_kpi_value 表的对象列表
        """
        results = []
        scored = self.score_all(current_values)
        for detail in scored["details"]:
            definition = self.definitions[detail["kpi_code"]]
            kv = KpiValue(
                kpi_id=definition.id or 0,
                data_date=data_date,
                current_value=detail["current_value"],
                version=version,
                score=detail["score"],
                calc_source="scoring_engine",
                calc_log=f"seg_order={detail['seg_order']}, segment={detail['segment_desc']}",
            )
            results.append(kv)
        return results

    # ===================== 7. 工具方法 =====================
    def list_kpi_codes(self) -> List[str]:
        """列出所有指标代码"""
        return list(self.definitions.keys())

    def get_kpi_info(self, kpi_code: str) -> Dict:
        """获取指标完整信息 (用于显示)"""
        if kpi_code not in self.definitions:
            raise KeyError(f"指标 {kpi_code} 不存在")
        return {
            "definition": self.definitions[kpi_code],
            "rule": self.rules[kpi_code],
            "segments": self.segments[kpi_code],
        }


# ===================== 8. 演示 (基于 prcp_basic_20251231_v4.xlsx 中信实测) =====================
def demo():
    """演示: 中信银行 2025-12-31 数据"""
    print("=" * 70)
    print("中信银行 2025-12-31 评分演示 (LCR/NSFR/EVE/CAR/ROE)")
    print("=" * 70)

    # 创建评分引擎 (使用默认配置)
    engine = ScoringEngine()
    print(f"\n方案: {engine.scheme.scheme_name} ({engine.scheme.scheme_code})")
    print(f"指标数: {len(engine.list_kpi_codes())}")

    # 中信银行 2025-12-31 实测值
    citic_values = {
        "LCR": 1.4729,    # 147.29%
        "NSFR": 1.0452,   # 104.52%
        "EVE": 10.54,     # 10.54%（百分数口径）
        "CAR": 0.1280,    # 12.80%（CAR 公式校准值）
        "ROE": 0.0961,    # 9.61% (2026 H1)
        "IBL": 0.3151,    # 31.51%
        "LR": 0.0673,     # 6.73%
    }

    # 批量评分
    result = engine.score_all(citic_values)
    result["data_date"] = "2025-12-31"

    print(f"\n数据日期: {result['data_date']}")
    print(f"总综合分: {result['total_score']}")
    print(f"缺失指标: {result['missing']}")
    print()
    print(f"{'指标':<6}{'实测':<10}{'段位':<18}{'分数':<8}{'说明':<20}")
    print("-" * 70)
    for d in result["details"]:
        # EVE 已是百分数口径，LCR/NSFR 为倍数，其余为小数 → 统一折成百分数展示
        val = d["current_value"] if d["kpi_code"] == "EVE" else d["current_value"] * 100
        print(f"{d['kpi_code']:<6}{val:<10.2f}{d['segment_desc']:<18}"
              f"{d['score']:<8.0f}{d['kpi_name']:<20}")

    return result


# ===================== 9. 测试 =====================
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("运行 prcp 评分引擎演示")
    print("=" * 70)
    demo()

    # 单指标评分演示
    print("\n" + "=" * 70)
    print("单指标评分演示")
    print("=" * 70)
    engine = ScoringEngine()

    print("\nLCR 147.29%:")
    r = engine.score_indicator("LCR", 1.4729)
    print(f"  段位: {r['segment_desc']}, score={r['score']}")

    print("\nEVE 10.54% (越低越好):")
    r = engine.score_indicator("EVE", 10.54)
    print(f"  段位: {r['segment_desc']}, score={r['score']}")

    print("\nCAR 0.10 (触发红线):")
    try:
        r = engine.score_indicator("CAR", 0.10)
        print(f"  段位: {r['segment_desc']}, score={r['score']}")
    except KeyError:
        pass  # 不可能

    # 边界测试
    print("\n边界测试:")
    print(f"  LCR 0.95 (低于红线): score={engine.score_indicator('LCR', 0.95)['score']}")
    print(f"  EVE 18 (高于红线): score={engine.score_indicator('EVE', 18.0)['score']}")

    # 缺失指标
    print("\n缺失指标测试:")
    partial = {"LCR": 1.5}  # 只传 LCR
    r = engine.score_all(partial)
    print(f"  传入 1 个指标, missing={r['missing']}, total_score={r['total_score']}")

    # 异常指标代码
    print("\n异常指标代码测试:")
    try:
        engine.score_indicator("UNKNOWN", 1.0)
    except KeyError as e:
        print(f"  KeyError: {e}")