"""Source workbook leaf accounts and exogenous principal preparation."""
from datetime import date, datetime
import math

from openpyxl import load_workbook

from .t0 import (allocate_other_to_65,source_65_original_buckets,
                 source_65_remaining_buckets)

from .account_rules import CONTROLLED,CASH,account_interest_enabled

def _t0_l_percent_to_decimal(value):
    """L is already stored as an annual decimal; preserve its value."""
    return float(0.0 if value is None or value=='' else value)


def _blank_as_zero(value):
    """Blank numeric T0 value cells represent zero; nonblank invalid cells fail later."""
    return 0.0 if value is None or value=='' else value


def latest_t0_workbook(directory,account_codes=None):
    """Select the workbook with the latest date read from column B."""
    from pathlib import Path
    root = Path(directory)
    candidates = [path for pattern in ('*.xlsx', '*.xlsm') for path in root.glob(pattern)
                  if path.is_file() and not path.name.startswith('~$')]
    if not candidates:
        raise FileNotFoundError('No T0 .xlsx/.xlsm workbook found in {}'.format(root))
    dated=[]
    for path in candidates:
        workbook=load_workbook(path,read_only=True,data_only=True)
        try:
            dates=[_source_date(sheet,account_codes) for sheet in workbook.worksheets]
            dates=[value for value in dates if value is not None]
            if dates:dated.append((max(dates),path))
        finally:
            workbook.close()
    if not dated:
        raise ValueError('No workbook contains positional T0 account rows with a valid date in column B')
    newest=max(item[0] for item in dated)
    matches=[path for day,path in dated if day==newest]
    if len(matches)!=1:
        raise ValueError('Multiple T0 workbooks share the latest data date {}: {}'.format(
            newest,', '.join(str(path) for path in matches)))
    return matches[0]


def _source_date(sheet,account_codes=None):
    expected=set(account_codes)|{CASH} if account_codes else None
    dates=set();codes=set()
    for row in sheet.iter_rows(min_row=3,max_col=215,values_only=True):
        if (len(row)>10 and row[7] is not None
                and (expected is None or row[7] in expected)):
            codes.add(row[7])
            value=row[1]
            if isinstance(value,datetime):value=value.date()
            elif isinstance(value,int) and len(str(value))==8:
                value=date(int(str(value)[:4]),int(str(value)[4:6]),int(str(value)[6:]))
            elif isinstance(value,str):
                try:value=date.fromisoformat(value[:10])
                except ValueError:continue
            if isinstance(value,date):dates.add(value)
    if len(dates)!=1 or not codes or (expected is not None and codes!=expected):
        return None
    return next(iter(dates))


def read_layout(path, account_codes=None):
    """Keep source leaves keyed by code/date; use parents only for reconciliation.

    Source and returned amounts are CNY yuan; regulatory columns are
    retained as source observations, never converted into paper roles.
    """
    # The initialized schema checks the displayed percentage number format;
    # normal mode exposes cell styles as well as values.
    workbook = load_workbook(path, read_only=False, data_only=True)
    try:
        if not account_codes:
            raise ValueError('Expected leaf account codes from the active account configuration')
        candidates = [workbook[name] for name in workbook.sheetnames
                      if _has_initialized_source_layout(workbook[name], account_codes)]
        if not candidates:
            sheet = max(workbook.worksheets, key=lambda item: item.max_column)
            rows = [(row[7], row[10]) for row in sheet.iter_rows(min_row=3, values_only=True)
                    if len(row) > 10 and row[7] is not None][:5]
            print('T0诊断 {} H/K前5行: {}'.format(sheet.title, rows))
            raise ValueError(
                'No T0 data sheet found in {} by column positions. Expected date in B, '
                'account code in H, balance in K, rate in L, original buckets in R:CE, '
                'remaining buckets in ET:HG, with account rows starting at row 3. Sheets: {}'
                .format(path, ', '.join(workbook.sheetnames)))
        if len(candidates) > 1:
            raise ValueError('Multiple T0 data sheets match the required column positions: ' +
                             ', '.join(sheet.title for sheet in candidates))
        return _read_initialized_source(candidates[0],account_codes)
    finally:
        workbook.close()


def _has_initialized_source_layout(sheet, account_codes):
    """Identify a T0 sheet using fixed cell positions and configured account codes."""
    expected = set(account_codes) | {CASH}
    found = set()
    for row in sheet.iter_rows(min_row=3, max_col=215, values_only=True):
        if len(row) <= 214 or row[7] not in expected:
            continue
        found.add(row[7])
        if found == expected:
            return True
    return found == expected


def _read_initialized_source(sheet, account_codes):
    """Read the 261013 T0 schema and apply only its explicit preprocessing rules."""
    if not account_codes:
        raise ValueError('Expected leaf account codes from the active account configuration')
    expected=set(account_codes)|{CASH}
    raw_rows={}
    for number,row in enumerate(sheet.iter_rows(min_row=3,values_only=True),3):
        code=row[7]
        if code in expected:
            if code in raw_rows:raise ValueError('Duplicate T0 account code: '+code)
            raw_rows[code]=(number,row)
    if set(raw_rows)!=expected:
        raise ValueError('Initialized T0 rows missing codes: '+', '.join(sorted(expected-set(raw_rows))))
    dates=set();accounts=[];cash=None
    for code,(number,row) in raw_rows.items():
        raw_date=row[1]
        if isinstance(raw_date,(date,datetime)):
            day=raw_date.strftime('%Y-%m-%d')
        elif isinstance(raw_date,int) and len(str(raw_date))==8:
            day='{}-{}-{}'.format(str(raw_date)[:4],str(raw_date)[4:6],str(raw_date)[6:])
        else:
            day=str(raw_date)
        dates.add(day)
        balance=_blank_as_zero(row[10])
        if isinstance(balance,bool) or not isinstance(balance,(int,float)) or not math.isfinite(balance) or balance<0:
            raise ValueError('Missing/invalid T0 principal balance in row {}'.format(number))
        if code==CASH:
            cash=balance
            continue
        original66=[_blank_as_zero(value) for value in row[17:83]]
        remaining66=[_blank_as_zero(value) for value in row[149:215]]
        try:
            original65=allocate_other_to_65(original66,code)
            remaining65=allocate_other_to_65(remaining66,code)
        except (TypeError,ValueError) as exc:
            raise ValueError('Missing/invalid 66-bucket T0 data in row {}: {}'.format(number,exc))
        principal=source_65_remaining_buckets(remaining65)
        rate=_blank_as_zero(row[11])
        enabled=account_interest_enabled({'account_code':code})
        if enabled:
            if isinstance(rate,bool) or not isinstance(rate,(int,float)) or not math.isfinite(rate):
                raise ValueError('Missing T0 weighted annual rate: '+code)
            annual_rate=_t0_l_percent_to_decimal(rate)
        else:
            rate=0.0
        # CF:ES has 66 rates; ignore the final Other cell and keep 65 terms.
        rate_cells=list(row[83:149])[:65]
        original_tenor_rates=None
        if any(value is not None for value in rate_cells):
            rate_cells=[_blank_as_zero(value) for value in rate_cells]
            if any(isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)
                   for value in rate_cells):
                raise ValueError('Expected 65 finite original-tenor rates: '+code)
            original_tenor_rates=[]
            for offset,value in enumerate(rate_cells):
                if not enabled and float(value)==0.0:
                    original_tenor_rates.append(0.0)
                else:
                    # Workbook rates are percentage points; engine rates are
                    # annual decimals. Preserve all 65 tenor observations.
                    original_tenor_rates.append(float(value)/100.0)
        original=source_65_original_buckets(original65)
        side='A' if code.startswith('S01') else 'L' if code.startswith('S02') else None
        if side is None:raise ValueError('Cannot determine balance-sheet side for '+code)
        account=dict(account_code=code,data_date=day,name=str(row[9] or code),side=side,
            model_controlled=code in CONTROLLED,source_account_codes=[code],balance=float(balance),
            original_principal=original,remaining_principal=principal,
            remaining_principal_65=remaining65,
            remaining_semantics='principal_plus_separate_interest')
        if enabled:
            # Retain the explicitly supplied L-column weighted T0 annual rate
            # for the legacy T0 interest-plan path; it is not inferred from
            # the tenor-rate cells.
            account['weighted_rate_t0']=annual_rate
            account['weighted_rate_t0_unit']='annual_decimal'
        if original_tenor_rates is not None:
            account['t0_rates_65']=original_tenor_rates
        accounts.append(account)
    if len(dates)!=1 or cash is None:
        raise ValueError('Initialized T0 must have one date and a cash row')
    return dict(as_of_date=next(iter(dates)),amount_unit='CNY',grid_months=360,
        cash=float(cash),cash_account_code=CASH,accounts=accounts,
        remaining_semantics='principal_plus_separate_interest')


def configuration_template(layout, horizon, dividends):
    """Null requires human input; it never means zero growth or zero spread."""
    from .decision_buckets import decision_bucket_config
    return dict(amount_unit='CNY',horizon_months=horizon,
                decision_bucket_layout=decision_bucket_config(),
                new_business_interest_rule='market_plus_spread_simple_interest_at_maturity',
                interest_mode='t0_embedded_new_contracts',
                growth_convention='annual_decimal_divided_by_12',
                operating_cost=dict(monthly_total=None),
                dividends=dividends,
                accounts=[dict(account_code=r['account_code'],paper_role=None,
                               **({} if r['model_controlled'] else {'business_growth_rate_annual':None}))
                          for r in layout['accounts']])


def load_grouped_inputs(layout,configuration,market_paths):
    """Current contract: existing total cashflows and new-business templates."""
    from .cashflow_inputs import load_cashflow_inputs
    if configuration.get('growth_convention')!='annual_decimal_divided_by_12':
        raise ValueError('Explicit monthly growth convention required')
    if configuration.get('interest_mode')!='t0_embedded_new_contracts':
        raise ValueError('Only existing total cashflows plus new contract cashflows are supported')
    return load_cashflow_inputs(layout,configuration,market_paths)
