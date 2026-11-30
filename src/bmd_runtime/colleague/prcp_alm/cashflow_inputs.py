"""Initialize T0 principal, interest and total plans before the first decision."""
import torch
from .accounts import AccountSpec,AccountBook,validate_books
from .market_tenors import extend_market_tenors
from .account_rules import account_interest_enabled,CONTROLLED
from .decision_buckets import BUCKET_COUNT,DECISION_BUCKETS,decision_bucket_config
from .t0 import t0_interest_plan

def load_cashflow_inputs(layout,configuration,market):
    """Build missing T0 interest plans at engine initialization from L rates."""
    horizon=configuration.get('horizon_months')
    if type(horizon) is not int or horizon<1:
        raise ValueError('Explicit positive horizon_months required in account configuration')
    if configuration.get('new_business_interest_rule','market_plus_spread_simple_interest_at_maturity')!='market_plus_spread_simple_interest_at_maturity':
        raise ValueError('Only market-plus-spread simple interest paid at maturity is supported')
    if configuration.get('decision_bucket_layout',decision_bucket_config())!=decision_bucket_config():
        raise ValueError('Decision bucket layout must match 65 source maturity buckets')
    if layout.get('amount_unit')!='CNY':raise ValueError('Explicit CNY yuan amount unit required')
    if configuration.get('amount_unit')!='CNY':raise ValueError('Account configuration must declare CNY yuan')
    if layout.get('grid_months')!=360:raise ValueError('Current workbook requires 360 monthly terms')
    market=extend_market_tenors(market,360)
    # The first curve is the T0 government curve. Its date is checked by the
    # scenario-pack readers before this shared initializer is called.
    t0_curve=market[:,0,:]
    if configuration.get('as_of_date') is not None and configuration['as_of_date']!=layout['as_of_date']:
        raise ValueError('T0 date mismatch')
    if 'penalties_file' in configuration or 'constraints' in configuration:
        raise ValueError('Legacy constraints are unsupported; use the four workbook rule scores in training')
    if 'dividends_file' in configuration:
        raise ValueError('Inline dividends in the account configuration')
    entries=configuration['accounts'];mapping={r['account_code']:r for r in entries}
    if len(mapping)!=len(entries) or set(mapping)!={r['account_code'] for r in layout['accounts']}:
        raise ValueError('Exact account-code configuration required')
    books=[];roles={}
    reserve_rule=configuration.get('reserve_rule')
    reserve_code=(reserve_rule or {}).get('reserve_account_code')
    for row in layout['accounts']:
        cfg=mapping[row['account_code']];code=row['account_code']
        if cfg.get('data_date',row['data_date'])!=row['data_date']:raise ValueError('T0 date mismatch')
        if cfg.get('name',row['name'])!=row['name']:raise ValueError('Account name mismatch')
        if cfg.get('model_controlled',row['model_controlled'])!=row['model_controlled']:
            raise ValueError('Control mismatch')
        if 'years' in cfg:raise ValueError('Use one fixed business growth rate and spread per account')
        expected_rule='cashflow_decision' if row['model_controlled'] else 'cashflow_rollover'
        if cfg.get('transition_rule',expected_rule)!=expected_rule:raise ValueError('Unsupported transition rule')
        enabled=(True if code==reserve_code else account_interest_enabled(cfg))
        group=CONTROLLED[code] if row['model_controlled'] else 'S' if row['side']=='L' else 'R' if enabled else 'O'
        def vector(values):return (market.new_tensor(values)/1e6)[None,:].expand(market.shape[0],-1).clone()
        principal_values=row.get('remaining_principal')
        interest_values=row.get('remaining_interest')
        if code==reserve_code and principal_values is None:
            raise ValueError('Reserve account requires identified T0 principal for the monthly reserve rule')
        split_available=principal_values is not None
        if not split_available:
            raise ValueError('T0 principal schedule is required; total cashflows cannot substitute for principal: '+code)
        if split_available:
            if len(principal_values)!=360:
                raise ValueError('T0 principal plan must contain 360 months: '+code)
            principal=vector(principal_values)
            values=row.get('remaining_total_cashflows')
            if interest_values is not None:
                if len(interest_values)!=360:
                    raise ValueError('T0 interest plan must contain 360 months: '+code)
                interest=vector(interest_values)
                cf=principal+interest
            elif values is not None:
                if len(values)!=360:
                    raise ValueError('T0 total cashflow plan must contain 360 months: '+code)
                # Preserve the supplied T0 plan exactly. This subtraction only
                # exposes the provided interest component; it never reprices T0.
                cf=vector(values)
                interest=cf-principal
            elif not enabled:
                interest=vector([0.0]*360);cf=principal+interest
            else:
                weighted_rate=row.get('weighted_rate_t0')
                if weighted_rate is None:
                    raise ValueError('T0 preprocessing requires L-column weighted_rate_t0: '+code)
                if row.get('weighted_rate_t0_unit','annual_decimal')!='annual_decimal':
                    raise ValueError('T0 L-column rate must already be in annual decimal units: '+code)
                remaining_65=row.get('remaining_principal_65')
                if remaining_65 is None:
                    raise ValueError('T0 preprocessing requires 65 remaining-principal buckets: '+code)
                interest_65=t0_interest_plan(row['balance'],remaining_65,float(weighted_rate))
                from .decision_buckets import expansion_matrix
                interest_tensor=market.new_tensor(interest_65)
                interest_360=interest_tensor @ expansion_matrix(market)
                interest=vector(interest_360)
                cf=principal+interest
            if values is not None and not torch.allclose(cf,vector(values),atol=1e-4,rtol=1e-8):
                raise ValueError('T0 principal plus interest must match total cashflows: '+code)
            balance=principal.sum(-1)
        from .decision_buckets import original_bucket_weights
        original_monthly=vector(row['original_principal'])
        original=original_bucket_weights(original_monthly)
        remaining=original_bucket_weights(principal)
        zero_t0_account=(not bool((original.abs()>1e-6).any()) and
                         not bool((remaining.abs()>1e-6).any()))
        decision_buckets=()
        if group in ('B','K'):
            eligible=torch.where(original.mean(0)>0)[0].tolist()
            decision_buckets=tuple(DECISION_BUCKETS[index] for index in eligible)
            if not decision_buckets and not zero_t0_account:
                raise ValueError('Decision account has no positive T0 original-maturity bucket: '+code)
        # B/K amounts are chosen by the policy; growth is only an automatic-account input.
        business_growth_rate=None if row['model_controlled'] else cfg['business_growth_rate_annual']
        spread_65=None
        spread_table=layout.get('t0_interest_spread_65',{})
        if enabled:
            if code not in spread_table:
                raise ValueError('Missing fixed T0 interest spread table entry: '+code)
            spreads_annual=spread_table[code]
            if (not isinstance(spreads_annual,(list,tuple)) or len(spreads_annual)!=BUCKET_COUNT or
                    any(not isinstance(x,(int,float)) or not torch.isfinite(torch.tensor(float(x)))
                        for x in spreads_annual)):
                raise ValueError('T0 interest spread must contain 65 finite annual decimals: '+code)
            spreads=torch.as_tensor(spreads_annual,dtype=market.dtype,device=market.device)
            spread_65=tuple((spreads*10000.0).detach().cpu().tolist())
        if enabled and spread_65 is None:
            raise ValueError('Interest-bearing account requires 65 workbook tenor rates: '+code)
        spec=AccountSpec(code,'CNY',group,business_growth_rate,enabled,
                         'cashflow_decision' if group in ('B','K') else 'cashflow_rollover',
                         'market_plus_spread_simple_at_maturity' if enabled else 'noninterest',
                         spread_bps_65=spread_65,grid_months=360,decision_buckets=decision_buckets,remaining_kind='total_cashflows',
                         zero_t0_account=zero_t0_account)
        books.append(AccountBook(spec,principal,original,cf,balance,interest,split_available))
        roles[code]=cfg['paper_role']
    validate_books(books)
    dividends=configuration.get('dividends')
    cost={**configuration['operating_cost']}
    if set(cost)!={'monthly_total'}:raise ValueError('Operating cost accepts only monthly_total in CNY')
    cost['monthly_total']/=1e6
    dividends=dividends.copy() if dividends is not None else None
    if dividends is not None:
        for name in ('profit_threshold','minimum_cash_retained'):
            if name in dividends:dividends[name]/=1e6
    return books,dict(cash=market.new_full((market.shape[0],),layout['cash']/1e6),roles=roles,
        operating_cost_config=cost,
        n_steps=horizon,
        cash_account_code=layout.get('cash_account_code'),dividend_config=dividends,
        reserve_rule=reserve_rule)
