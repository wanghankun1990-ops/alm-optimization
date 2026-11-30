from __future__ import annotations

"""Single account ledger: settle/age principal and interest plans, then append new contracts."""
from dataclasses import dataclass,replace
from contextlib import nullcontext
import torch
from .accounts import validate_books
from .transitions import operating_cost,t0_issuance_terms
from .market_tenors import extend_market_tenors
from .dividends import resolve_dividend_config,calculate_dividend
from .decision_buckets import BUCKET_COUNT,DECISION_BUCKETS,bucket_totals,original_bucket_weights,representative_tenor_months
from .contract_provenance import original_bucket
from .cash_policy import load_cash_policy
from .accounts import resolve_valuation_basis

CASH_TOPUP_FINANCING_ACCOUNT='S020102010500'
def _apply_cash_topup(t,cash,books,templates,ref,added_principal,
                      added_cashflow,known_cashflows,move):
    """Issue one-month financing so cash is at least the configured floor."""
    policy=load_cash_policy()
    if not policy['cash_topup_enabled']:
        return cash,None
    target_cny=policy['minimum_cash_cny']
    shortfall=(ref.new_full(cash.shape,target_cny/1e6)-cash).clamp_min(0.0)
    if not (shortfall>0).any():
        return cash,None
    index=next((i for i,b in enumerate(books)
                if b.spec.account_id==CASH_TOPUP_FINANCING_ACCOUNT),None)
    if index is None:
        raise ValueError('Cash top-up financing account is missing: '+CASH_TOPUP_FINANCING_ACCOUNT)
    book=books[index];template=templates[CASH_TOPUP_FINANCING_ACCOUNT]
    action=ref.new_zeros((ref.shape[0],BUCKET_COUNT));action[:,0]=shortfall
    eligibility=template['eligible'][t][:,0].to(action.dtype)
    issued=shortfall*eligibility
    if (shortfall-issued>1e-6).any():
        raise ValueError('One-month cash top-up financing is ineligible')
    principal_add=ref.new_zeros((ref.shape[0],360));principal_add[:,0]=issued
    cf_add=ref.new_zeros((ref.shape[0],360))
    cf_add[:,0]=issued*template['payments'][t][:,0]
    books[index]=replace(book,principal=book.principal+principal_add,
        balance=book.balance+issued,cashflows=book.cashflows+cf_add,
        interest_plan=book.interest_plan+(cf_add-principal_add))
    added_principal[CASH_TOPUP_FINANCING_ACCOUNT]+=issued
    added_cashflow[CASH_TOPUP_FINANCING_ACCOUNT]+=cf_add.sum(-1)
    known_cashflows[CASH_TOPUP_FINANCING_ACCOUNT]+=cf_add
    move['financing']+=issued
    return cash+issued,dict(executed=action,blocked=ref.new_zeros(action.shape),
                            added_cashflows=cf_add,cash_delta=issued)

@dataclass
class Decision:
    month:int
    horizon:int
    books:list
    curve:torch.Tensor
    state12:torch.Tensor
    initial_assets:torch.Tensor
    settled_model_cashflows:dict | None = None
    current_original_principal_65:object = None
    maturing_principal:dict | None = None

def _account_engine_steps(books,market_paths,*,cash,roles,
                       operating_cost_config,
                       n_steps,track_grad=False,
                       cash_account_code=None,dividend_config=None,training_mode=False,
                       valuation_basis=None,
                       skip_decision_state=False,
                       original_contract_principal=None,original_principal_weights_65=None,reserve_rule=None,_prepared=None):
    validate_books(books)
    valuation_basis=resolve_valuation_basis() if valuation_basis is None else valuation_basis
    if valuation_basis not in ('current_balance','p_i','discounted_value'):
        raise ValueError("valuation_basis must be 'current_balance', 'p_i', or 'discounted_value'")
    dividends=resolve_dividend_config(dividend_config)
    if type(n_steps) is not int or n_steps<1:raise ValueError('Positive monthly horizon required')
    books=[replace(b,principal=b.principal.clone(),
                   cashflows=b.cashflows.clone(),balance=b.balance.clone(),
                   interest_plan=b.interest_plan.clone() if b.interest_plan is not None else None) for b in books]
    provenance=None
    if original_contract_principal is not None:
        if set(original_contract_principal)!={b.spec.account_id for b in books}:
            raise ValueError('Every T0 account needs contract provenance')
        provenance={code:value.clone() for code,value in original_contract_principal.items()}
        for b in books:
            value=provenance[b.spec.account_id]
            if value.shape!=(b.cashflows.shape[0],BUCKET_COUNT,360) or value.dtype!=b.cashflows.dtype or value.device!=b.cashflows.device:
                raise ValueError('T0 contract provenance shape/dtype/device mismatch')
    ref=books[0].principal;m,n=ref.shape
    market_paths=extend_market_tenors(market_paths,n)
    if market_paths.shape!=(m,n_steps+1,n) or not torch.isfinite(market_paths).all():
        raise ValueError('Explicit market paths must cover all months and contain finite yields')
    if market_paths.dtype!=ref.dtype or market_paths.device!=ref.device or cash.shape!=(m,) or cash.dtype!=ref.dtype or cash.device!=ref.device or not torch.isfinite(cash).all():
        raise ValueError('Market/cash shape, dtype, device or finite-value mismatch')
    ids={b.spec.account_id for b in books}
    original_weight_versions={b.spec.account_id:b.original_tenor_weights_65._version for b in books}
    if any(b.spec.remaining_kind!='total_cashflows' for b in books):
        raise ValueError('Embedded T0 cashflows cannot be repriced or mixed with principal inputs')
    from .cashflow_contracts import prepare_templates,prepare_automatic_plans,age
    if _prepared is None:
        templates=prepare_templates(books,market_paths)
        automatic_plans=prepare_automatic_plans(books,templates,n_steps,reserve_rule=reserve_rule)
    else:
        templates,automatic_plans=_prepared
    known_cashflows={b.spec.account_id:torch.zeros_like(b.cashflows) for b in books}
    remaining_t0={b.spec.account_id:b.cashflows.clone() for b in books}
    if cash_account_code is not None and (not isinstance(cash_account_code,str) or not cash_account_code or cash_account_code in ids):
        raise ValueError('Cash account code must be unique nonempty text')
    if set(roles)!=ids:raise ValueError('Every account requires an explicit role')
    allowed={'B':{'bond'},'K':{'financing'},'R':{'enterprise','mortgage'},
             'S':{'demand','term'},'O':{'other_asset'}}
    for book in books:
        if roles[book.spec.account_id] not in allowed[book.spec.group]:
            raise ValueError('Unsupported account role: '+book.spec.account_id)
    issuance={book.spec.account_id:t0_issuance_terms(book) for book in books}
    decision_terms={}
    for book in books:
        if book.spec.group not in ('B','K'):continue
        eligible=torch.where(book.original_tenor_weights_65.mean(0)>0)[0].tolist()
        months=tuple(DECISION_BUCKETS[index] for index in eligible)
        if tuple(book.spec.decision_buckets)!=months:
            raise ValueError('Decision maturities must equal the T0 nonzero original tenors')
        decision_terms[book.spec.account_id]=set(months)
    # Validate absolute cost inputs before any decision provider is called.
    monthly_operating_cost=operating_cost(operating_cost_config,1.0,0)
    zero=ref.new_zeros(m);cash=cash.clone()
    values_cache={}
    role_indexes={key:torch.tensor(
        [i for i,b in enumerate(books) if roles[b.spec.account_id]==key],
        dtype=torch.long,device=ref.device)
        for key in ('bond','financing','enterprise','mortgage','demand','term','other_asset')}
    tenor_indexes=representative_tenor_months(ref)
    tenor_years=tenor_indexes.to(dtype=ref.dtype)/12.0
    # Market paths are fixed for the rollout; precompute the 65 discount
    # factors for each scenario/month rather than repeating powers per snapshot.
    discount_path=(1.0+market_paths.index_select(2,tenor_indexes-1)).pow(
        -tenor_years[None,None,:])
    def values(curve,discount):
        cache_key=(id(curve),id(discount),id(cash),tuple(id(book) for book in books))
        cached=values_cache.get(cache_key)
        if cached is not None:return cached
        balance_rows={b.spec.account_id:b.balance for b in books}
        p_i_rows={b.spec.account_id:(b.cashflows.sum(-1) if b.t0_split_available else b.balance)
                  for b in books}
        monthly_cashflows=torch.stack([
            b.cashflows if b.spec.interest_enabled else torch.zeros_like(b.cashflows)
            for b in books],dim=1)
        short_buckets=monthly_cashflows[...,:60]
        long_buckets=monthly_cashflows[...,60:].reshape(m,len(books),5,60).sum(-1)
        bucket_p_i=torch.cat((short_buckets,long_buckets),dim=-1)
        discounted_matrix=(bucket_p_i*discount[:,None,:]).sum(-1)
        discounted_matrix=torch.stack([
            discounted_matrix[:,j] if b.spec.interest_enabled else b.balance
            for j,b in enumerate(books)],dim=1)
        discounted_rows={b.spec.account_id:discounted_matrix[:,j]
                         for j,b in enumerate(books)}
        def aggregate(row_amounts):
            matrix=torch.stack([row_amounts[b.spec.account_id] for b in books],dim=1)
            totals={key:(matrix.index_select(1,indexes).sum(-1) if indexes.numel() else zero)
                    for key,indexes in role_indexes.items()}
            assets=cash+totals['bond']+totals['enterprise']+totals['mortgage']+totals['other_asset']
            liab=totals['financing']+totals['demand']+totals['term']
            return totals,assets,liab,assets-liab
        balance_totals,assets,liab,equity=aggregate(balance_rows)
        p_i_totals,p_i_assets,p_i_liab,p_i_equity=aggregate(p_i_rows)
        discounted_totals,discounted_assets,discounted_liab,discounted_equity=aggregate(discounted_rows)
        result={'balance_rows':balance_rows,'balance_totals':balance_totals,
                'assets':assets,'liabilities':liab,'equity':equity,
                'p_i_rows':p_i_rows,'p_i_totals':p_i_totals,
                'p_i_assets':p_i_assets,'p_i_liabilities':p_i_liab,
                'p_i_equity':p_i_equity,'discounted_rows':discounted_rows,
                'discounted_totals':discounted_totals,
                'discounted_assets':discounted_assets,
                'discounted_liabilities':discounted_liab,
                'discounted_equity':discounted_equity}
        values_cache[cache_key]=result
        return result
    def state(curve,previous,discount):
        amounts=values(curve,discount)
        basis_key={'current_balance':'balance','p_i':'p_i','discounted_value':'discounted'}[valuation_basis]
        v=amounts['balance_totals'] if basis_key=='balance' else amounts['p_i_totals'] if basis_key=='p_i' else amounts['discounted_totals']
        e=amounts['equity'] if basis_key=='balance' else amounts['p_i_equity'] if basis_key=='p_i' else amounts['discounted_equity']
        worst=e
        return torch.stack((cash,v['bond'],v['demand'],v['term'],v['financing'],e,
                            v['enterprise']+v['mortgage'],v['mortgage'],v['enterprise'],curve[:,0],worst,previous),-1)
    def keep(x):return x.clone() if track_grad else x.detach().clone()
    with nullcontext():
        initial_values=values(market_paths[:,0],discount_path[:,0])
        initial_assets=initial_values['assets'] if valuation_basis=='current_balance' else initial_values['p_i_assets'] if valuation_basis=='p_i' else initial_values['discounted_assets']
        initial_equity=initial_values['equity'] if valuation_basis=='current_balance' else initial_values['p_i_equity'] if valuation_basis=='p_i' else initial_values['discounted_equity']
        if (initial_assets<=0).any():raise ValueError('Positive initial assets required')
        previous=initial_equity.clone()
        paths={} if training_mode else {k:[] for k in ('cash','assets','liabilities','equity','cash_residual')}
        p_i_totals={'assets':[],'liabilities':[],'equity':[]}
        discounted_totals_path={'assets':[],'liabilities':[],'equity':[]}
        balance_equity_path=[]
        rows={} if training_mode else {i:[] for i in ids}
        p_i_rows={} if training_mode else {i:[] for i in ids}
        principals={} if training_mode else {i:[] for i in ids}
        interest_paths={} if training_mode else {i:[] for i in ids}
        actions=[] if not training_mode else None
        states=[] if not training_mode else None
        dividend_rows=[]
        t0_receipts={} if training_mode else {i:[] for i in ids}
        rollover_paths={} if training_mode else {i:[] for i in ids}
        for t in range(n_steps+1):
            values_cache.clear()
            curve=market_paths[:,t];discount=discount_path[:,t];cash_before=cash.clone()
            prev_values=values(curve,discount)
            prev_snapshot={
                'cash':keep(cash),
                'account_balance_paths':{b.spec.account_id:keep(b.balance) for b in books},
                'account_p_i_paths':{i:keep(v) for i,v in prev_values['p_i_rows'].items()},
                'assets':keep(prev_values['assets']),
                'liabilities':keep(prev_values['liabilities']),
                'equity':keep(prev_values['equity']),
                'p_i_assets':keep(prev_values['p_i_assets']),
                'p_i_liabilities':keep(prev_values['p_i_liabilities']),
                'p_i_equity':keep(prev_values['p_i_equity']),
                'account_discounted_paths':{i:keep(v) for i,v in prev_values['discounted_rows'].items()},
                'discounted_assets':keep(prev_values['discounted_assets']),
                'discounted_liabilities':keep(prev_values['discounted_liabilities']),
                'discounted_equity':keep(prev_values['discounted_equity']),
                'remaining_total_cashflows_360':{b.spec.account_id:keep(b.cashflows) for b in books},
                'remaining_principal_360':{b.spec.account_id:(keep(b.principal) if b.t0_split_available else None) for b in books},
                'remaining_interest_360':{b.spec.account_id:(keep(b.interest_plan) if b.t0_split_available else None) for b in books},
            } if not training_mode else {
                'cash':keep(cash),
                'account_balance_paths':{b.spec.account_id:keep(b.balance) for b in books},
                'account_p_i_paths':prev_values['p_i_rows'],
                'remaining_total_cashflows_360':{b.spec.account_id:b.cashflows for b in books},
                'remaining_principal_360':{b.spec.account_id:(b.principal if b.t0_split_available else None) for b in books},
                'remaining_interest_360':{b.spec.account_id:(b.interest_plan if b.t0_split_available else None) for b in books},
                'assets':keep(prev_values['assets']),
                'liabilities':keep(prev_values['liabilities']),
                'equity':keep(prev_values['equity']),
                'p_i_assets':keep(prev_values['p_i_assets']),
                'p_i_liabilities':keep(prev_values['p_i_liabilities']),
                'p_i_equity':keep(prev_values['p_i_equity']),
                'account_discounted_paths':{i:v for i,v in prev_values['discounted_rows'].items()},
                'discounted_assets':keep(prev_values['discounted_assets']),
                'discounted_liabilities':keep(prev_values['discounted_liabilities']),
                'discounted_equity':keep(prev_values['discounted_equity']),
            }
            move={k:zero.clone() for k in ('loans','other_assets','deposits','bond_receipts','debt_service','purchases','financing','cost','dividend')}
            settled={b.spec.account_id:zero.clone() for b in books if b.spec.group in ('B','K')}
            accrued={i:zero.clone() for i in ids}
            initial_receipt={i:zero.clone() for i in ids};rolled={i:zero.clone() for i in ids}
            matured_principal={i:zero.clone() for i in ids}
            matured_interest={i:zero.clone() for i in ids}
            matured_cashflow={i:zero.clone() for i in ids}
            added_principal={i:zero.clone() for i in ids}
            added_cashflow={i:zero.clone() for i in ids}
            automatic_rollover_pricing={}
            if t:
                for j,b in enumerate(books):
                    i=b.spec.account_id;g=b.spec.group
                    if i in automatic_plans:
                        step=automatic_plans[i][t-1]
                        accrued[i]=step['interest'];initial_receipt[i]=step['t0_receipt'];rolled[i]=step['rollover']
                        matured_cashflow[i]=step['t0_receipt']
                        matured_principal[i]=b.principal[:,0]
                        matured_interest[i]=step['interest'] * (-1 if g=='S' else 1)
                        added_principal[i]=step['rollover']
                        added_cashflow[i]=step['rollover']
                        if 'rollover_principal_by_month' in step:
                            automatic_rollover_pricing[i]={
                                'rollover_principal_by_month':step['rollover_principal_by_month'],
                                'rollover_interest_by_month':step['rollover_interest_by_month'],
                                'market_rate':step['rollover_market_rate'],
                                'annual_rate':step['rollover_annual_rate'],
                            }
                        key='deposits' if g=='S' else 'other_assets' if g=='O' else 'loans'
                        move[key]+=step['cash_delta']
                        books[j]=replace(b,principal=step['principal'],cashflows=step['cashflows'],
                            balance=step['principal'].sum(-1),
                            interest_plan=step['interest_plan'])
                        if provenance is not None:
                            provenance[i]=torch.cat((provenance[i][...,1:],
                                                     torch.zeros_like(provenance[i][...,:1])),-1)
                            template=templates[i]
                            added=step['rollover'][:,None]*template['weights']
                            for slot,term in enumerate(template['months']):
                                provenance[i][:,original_bucket(term),term-1]+=added[:,slot]
                        continue
                    sign=-1 if g in ('S','K') else 1
                    receipt=b.cashflows[:,0]
                    matured_cashflow[i]=receipt
                    matured_principal[i]=b.principal[:,0]
                    matured_interest[i]=(b.interest_plan[:,0] if b.interest_plan is not None
                                         else receipt-b.principal[:,0])
                    if g in ('B','K'):settled[i]=receipt.clone()
                    accrued[i]=(sign*b.interest_plan[:,0] if b.t0_split_available else
                                sign*(known_cashflows[i][:,0]-b.principal[:,0]))
                    initial_receipt[i]=sign*remaining_t0[i][:,0]
                    known_cashflows[i]=age(known_cashflows[i]);remaining_t0[i]=age(remaining_t0[i])
                    p=age(b.principal);cf=age(b.cashflows)
                    key='bond_receipts' if g=='B' else 'debt_service' if g=='K' else 'deposits' if g=='S' else 'other_assets' if g=='O' else 'loans'
                    move[key]+=sign*receipt
                    ip=age(b.interest_plan) if b.interest_plan is not None else None
                    books[j]=replace(b,principal=p,cashflows=cf,
                        balance=p.sum(-1),interest_plan=ip)
                    if provenance is not None:
                        provenance[i]=torch.cat((provenance[i][...,1:],
                                                 torch.zeros_like(provenance[i][...,:1])),-1)
                move['cost']=-torch.full_like(cash,monthly_operating_cost)
                cash=cash+sum(move.values())
                # `prev` is the state carried forward from the prior post:
                # after this month's maturities settle and schedules age,
                # but before the model submits this month's actions.
                prev_values=values(curve,discount)
                prev_snapshot={
                    'cash':keep(cash),
                    'account_balance_paths':{b.spec.account_id:keep(b.balance) for b in books},
                    'account_p_i_paths':{i:keep(v) for i,v in prev_values['p_i_rows'].items()},
                    'assets':keep(prev_values['assets']),
                    'liabilities':keep(prev_values['liabilities']),
                    'equity':keep(prev_values['equity']),
                    'p_i_assets':keep(prev_values['p_i_assets']),
                    'p_i_liabilities':keep(prev_values['p_i_liabilities']),
                    'p_i_equity':keep(prev_values['p_i_equity']),
                    'account_discounted_paths':{i:keep(v) for i,v in prev_values['discounted_rows'].items()},
                    'discounted_assets':keep(prev_values['discounted_assets']),
                    'discounted_liabilities':keep(prev_values['discounted_liabilities']),
                    'discounted_equity':keep(prev_values['discounted_equity']),
                    'remaining_total_cashflows_360':{b.spec.account_id:(keep(b.cashflows) if not training_mode else b.cashflows) for b in books},
                    'remaining_principal_360':{b.spec.account_id:((keep(b.principal) if not training_mode else b.principal) if b.t0_split_available else None) for b in books},
                    'remaining_interest_360':{b.spec.account_id:((keep(b.interest_plan) if not training_mode else b.interest_plan) if b.t0_split_available else None) for b in books},
                }
            decision_snapshot=None
            executed={}
            if 0<t<=n_steps:
                current_original=({i:value.sum(-1) for i,value in provenance.items()}
                                  if provenance is not None else None)
                decision_state=(None if skip_decision_state else state(curve,previous,discount))
                next_maturing={}
                for b in books:
                    if b.spec.group in ('B','K'):
                        if not b.t0_split_available:
                            raise ValueError('Paper benchmark requires identified maturing principal: '+b.spec.account_id)
                        next_maturing[b.spec.account_id]=b.principal[:,0]
                decision=Decision(t,n_steps,books,curve,decision_state,initial_assets,
                                  settled,current_original,next_maturing)
                decision_values=values(curve,discount)
                decision_snapshot={
                    'cash':keep(cash),'assets':keep(decision_values['assets']),
                    'liabilities':keep(decision_values['liabilities']),
                    'equity':keep(decision_values['equity']),
                    'p_i_assets':keep(decision_values['p_i_assets']),
                    'p_i_liabilities':keep(decision_values['p_i_liabilities']),
                    'p_i_equity':keep(decision_values['p_i_equity']),
                    'account_discounted_paths':{i:keep(v) for i,v in decision_values['discounted_rows'].items()},
                    'discounted_assets':keep(decision_values['discounted_assets']),
                    'discounted_liabilities':keep(decision_values['discounted_liabilities']),
                    'discounted_equity':keep(decision_values['discounted_equity']),
                    'account_balance_paths':{b.spec.account_id:keep(b.balance) for b in books},
                    'account_p_i_paths':{i:keep(v) for i,v in decision_values['p_i_rows'].items()},
                    'remaining_total_cashflows_360':{b.spec.account_id:keep(b.cashflows) for b in books},
                    'remaining_principal_360':{b.spec.account_id:(keep(b.principal) if b.t0_split_available else None) for b in books},
                    'remaining_interest_360':{b.spec.account_id:(keep(b.interest_plan) if b.t0_split_available else None) for b in books},
                }
                proposed=yield decision
                if any(b.original_tenor_weights_65._version!=original_weight_versions[b.spec.account_id]
                       for b in books):
                    raise ValueError('T0 original 65-bucket proportions are fixed; only remaining terms may roll')
                expected={b.spec.account_id for b in books if b.spec.group in ('B','K')}
                if set(proposed)!=expected:raise ValueError('Decision must return every and only B/K leaf account')
                # Execute liability financing (K) first so its cash proceeds
                # are available before asset purchases (B) are budgeted.
                total_b_purchase = sum(
                    proposed[b.spec.account_id].sum(-1)
                    for b in books if b.spec.group == 'B')
                cash_before_actions = cash.clone()
                executed={}
                purchase_scale=None
                action_order=sorted(range(len(books)),
                                    key=lambda index:books[index].spec.group!='K')
                for j in action_order:
                    b=books[j]
                    i=b.spec.account_id;g=b.spec.group
                    if g not in ('B','K'):continue
                    if g=='B' and purchase_scale is None:
                        available_cash=cash.clamp(min=0)
                        purchase_scale=torch.minimum(
                            torch.ones_like(available_cash),
                            available_cash/total_b_purchase.clamp_min(1e-30))
                    template=templates[i]
                    payments=template['payments'][t]
                    action=proposed[i]
                    if action.dtype!=payments.dtype or action.device!=payments.device:raise ValueError('Action dtype/device mismatch')
                    if action.shape!=(payments.shape[0],BUCKET_COUNT) or not torch.isfinite(action).all() or (action<0).any():raise ValueError('Invalid decision action')
                    if b.spec.zero_t0_account:
                        if (action.abs()>1e-6).any():
                            raise ValueError('Zero-T0 decision account must have a zero action: '+i)
                    if g == 'B':
                        action=action*purchase_scale.unsqueeze(-1)
                    executed_amount=action*template['eligible_fraction'][t]
                    # Sum the bucket-to-month mapping before materializing any
                    # per-bucket cashflow cube. This is algebraically equal to
                    # action * bucket_to_month * eligibility, but uses a
                    # batched matrix product and a compact [scenario,360] mask.
                    bucket_amounts=action @ template['bucket_to_month']
                    monthly_eligible=template['eligible'][t].to(action.dtype)
                    maturity_principal=bucket_amounts*monthly_eligible
                    result=dict(executed=executed_amount,blocked=action-executed_amount,
                        added_cashflows=maturity_principal*payments,
                        cash_delta=executed_amount.sum(-1)*(-1 if g=='B' else 1))
                    added_principal[i]=maturity_principal.sum(-1)
                    added_cashflow[i]=result['added_cashflows'].sum(-1)
                    known_cashflows[i]+=result['added_cashflows']
                    executed[i]={k:keep(x) for k,x in result.items()}
                    p=b.principal.clone()
                    addition=maturity_principal
                    p=p+addition
                    cf=b.cashflows+result['added_cashflows']
                    added_interest=result['added_cashflows']-addition
                    ip=(b.interest_plan+added_interest if b.interest_plan is not None else None)
                    books[j]=replace(b,principal=p,
                        balance=p.sum(-1),cashflows=cf,
                        interest_plan=ip)
                    added_principal[i]=maturity_principal.sum(-1)
                    if provenance is not None:
                        provenance_allocation=(action.unsqueeze(-1)*
                            template['bucket_to_month'][None,:,:]*monthly_eligible[:,None,:])
                        provenance[i]=provenance[i]+provenance_allocation
                    key='purchases' if g=='B' else 'financing'
                    move[key]+=result['cash_delta'];cash=cash+result['cash_delta']
                # If the requested portfolio actions leave cash below the
                # minimum, issue one-month financing from account 2.2.1.5.
                # Principal arrives now; its one-month interest is included
                # in the newly added maturity cashflow.
                cash,topup_result=_apply_cash_topup(
                    t,cash,books,templates,ref,added_principal,added_cashflow,
                    known_cashflows,move)
                if topup_result is not None:
                    executed[CASH_TOPUP_FINANCING_ACCOUNT]=topup_result
                action_cash_tolerance=(8*torch.finfo(ref.dtype).eps*
                    (cash_before_actions.abs()+cash.abs())).clamp(min=1e-5)
                if ((cash < -action_cash_tolerance) &
                        (cash_before_actions >= -action_cash_tolerance)).any():
                    raise ValueError('Decision actions would make nonnegative cash negative')
                if t>0 and t%12==0:
                    dividend_values=values(curve,discount)
                    equity=(dividend_values['equity'] if valuation_basis=='current_balance' else
                            dividend_values['p_i_equity'] if valuation_basis=='p_i' else
                            dividend_values['discounted_equity'])
                    dividend_pre_snapshot={
                        'cash':keep(cash),
                        'assets':keep(dividend_values['assets']),
                        'liabilities':keep(dividend_values['liabilities']),
                        'equity':keep(dividend_values['equity']),
                        'p_i_assets':keep(dividend_values['p_i_assets']),
                        'p_i_liabilities':keep(dividend_values['p_i_liabilities']),
                        'p_i_equity':keep(dividend_values['p_i_equity']),
                        'discounted_assets':keep(dividend_values['discounted_assets']),
                        'discounted_liabilities':keep(dividend_values['discounted_liabilities']),
                        'discounted_equity':keep(dividend_values['discounted_equity']),
                        'account_balance_paths':{i:keep(v) for i,v in dividend_values['balance_rows'].items()},
                        'account_p_i_paths':{i:keep(v) for i,v in dividend_values['p_i_rows'].items()},
                        'account_discounted_paths':{i:keep(v) for i,v in dividend_values['discounted_rows'].items()},
                        'remaining_principal_360':{b.spec.account_id:(keep(b.principal) if b.t0_split_available else None) for b in books},
                        'remaining_interest_360':{b.spec.account_id:(keep(b.interest_plan) if b.t0_split_available else None) for b in books},
                        'remaining_total_cashflows_360':{b.spec.account_id:keep(b.cashflows) for b in books},
                    }
                    dividend=calculate_dividend(equity,previous,cash,dividends)
                    cash=cash-dividend;move['dividend']=-dividend
                    if cash_account_code in ids:
                        raise ValueError('Cash account code must not be a ledger account')
                    # Dividends are a cash outflow from the bank, so reduce the
                    # cash asset included in p_i equity before recording year end.
                    previous=equity-dividend
                    cash,topup_result=_apply_cash_topup(
                        t,cash,books,templates,ref,added_principal,added_cashflow,
                        known_cashflows,move)
                    if topup_result is not None:
                        executed[CASH_TOPUP_FINANCING_ACCOUNT]=topup_result
                if actions is not None:
                    actions.append(executed)
            elif t>0 and t%12==0:
                # Terminal annual closing; no new decision at H.
                terminal_values=values(curve,discount)
                terminal_equity=(terminal_values['equity'] if valuation_basis=='current_balance' else
                                 terminal_values['p_i_equity'] if valuation_basis=='p_i' else
                                 terminal_values['discounted_equity'])
                dividend=calculate_dividend(terminal_equity,previous,cash,dividends)
                cash=cash-dividend
                move['dividend']=-dividend
                cash,_=_apply_cash_topup(
                    t,cash,books,templates,ref,added_principal,added_cashflow,
                    known_cashflows,move)
            amounts=values(curve,discount)
            rp=amounts['balance_rows'];v=amounts['balance_totals']
            a=amounts['assets'];l=amounts['liabilities'];e=amounts['equity']
            p_i_rows_now=amounts['p_i_rows'];p_i_v=amounts['p_i_totals']
            p_i_assets=amounts['p_i_assets'];p_i_liabilities=amounts['p_i_liabilities']
            p_i_equity=amounts['p_i_equity']
            discounted_rows_now=amounts['discounted_rows']
            discounted_assets=amounts['discounted_assets']
            discounted_liabilities=amounts['discounted_liabilities']
            discounted_equity=amounts['discounted_equity']
            residual=cash-cash_before-sum(move.values())
            if not all(torch.isfinite(x).all() for x in (a,l,e,cash,residual)):
                raise ValueError(f'Nonfinite account ledger at month {t}')
            roundoff_scale=cash.abs()+cash_before.abs()+sum(value.abs() for value in move.values())
            tolerance=(8*torch.finfo(ref.dtype).eps*roundoff_scale).clamp(min=1e-5)
            if (residual.abs()>tolerance).any():raise ValueError('Cash movements do not reconcile')
            if not training_mode:
                for k,x in [('cash',cash),('assets',a),('liabilities',l),('equity',e),('cash_residual',residual)]:paths[k].append(keep(x))
                for i,x in rp.items():rows[i].append(keep(x))
                for b in books:
                    p_i_rows[b.spec.account_id].append(keep(p_i_rows_now[b.spec.account_id]))
                for b in books:
                    i=b.spec.account_id;principals[i].append(keep(b.principal.sum(-1)));interest_paths[i].append(keep(accrued[i]))
                    t0_receipts[i].append(keep(initial_receipt[i]));rollover_paths[i].append(keep(rolled[i]))
                states.append(keep(state(curve,previous,discount)))
            p_i_totals['assets'].append(keep(p_i_assets))
            p_i_totals['liabilities'].append(keep(p_i_liabilities))
            p_i_totals['equity'].append(keep(p_i_equity))
            balance_equity_path.append(keep(e))
            discounted_totals_path['assets'].append(keep(discounted_assets))
            discounted_totals_path['liabilities'].append(keep(discounted_liabilities))
            discounted_totals_path['equity'].append(keep(discounted_equity))
            dividend_rows.append(keep(-move['dividend']))
            event_value=(lambda x:x) if training_mode else keep
            post={'cash':event_value(cash),'assets':event_value(a),
                  'liabilities':event_value(l),'equity':event_value(e),
                  'account_balance_paths':{i:event_value(value) for i,value in rp.items()}}
            post['p_i_assets']=event_value(p_i_assets)
            post['p_i_liabilities']=event_value(p_i_liabilities)
            post['p_i_equity']=event_value(p_i_equity)
            post['account_p_i_paths']={i:event_value(value) for i,value in p_i_rows_now.items()}
            post['account_discounted_paths']={i:event_value(value) for i,value in discounted_rows_now.items()}
            post['discounted_assets']=event_value(discounted_assets)
            post['discounted_liabilities']=event_value(discounted_liabilities)
            post['discounted_equity']=event_value(discounted_equity)
            if training_mode:
                post['cashflows_360']={b.spec.account_id:b.cashflows for b in books}
                post['remaining_total_cashflows_360']=post['cashflows_360']
                post['remaining_principal_360']={b.spec.account_id:(b.principal if b.t0_split_available else None) for b in books}
                post['remaining_interest_360']={b.spec.account_id:(b.interest_plan if b.t0_split_available else None) for b in books}
            else:
                post.update({
                       'remaining_cashflows_65':{b.spec.account_id:keep(bucket_totals(b.cashflows)) for b in books},
                       'remaining_principal_65':{b.spec.account_id:(keep(bucket_totals(b.principal)) if b.t0_split_available else None) for b in books},
                       'remaining_interest_65':{b.spec.account_id:(keep(bucket_totals(b.interest_plan)) if b.t0_split_available else None) for b in books},
                       'cashflows_360':{b.spec.account_id:keep(b.cashflows) for b in books},
                       'remaining_principal_360':{b.spec.account_id:(keep(b.principal) if b.t0_split_available else None) for b in books},
                       'remaining_interest_360':{b.spec.account_id:(keep(b.interest_plan) if b.t0_split_available else None) for b in books},
                    })
            month_result={'month':t,'cash':keep(cash),'assets':keep(a),'liabilities':keep(l),
                   'equity':keep(e),'dividend':keep(-move['dividend']),
                   'dividend_pre':(dividend_pre_snapshot if t>0 and t%12==0 else None),
                   'initial':({'cash':keep(cash),'assets':keep(a),'liabilities':keep(l),
                               'equity':keep(e),'p_i_assets':keep(p_i_assets),
                               'p_i_liabilities':keep(p_i_liabilities),
                               'p_i_equity':keep(p_i_equity),
                               'discounted_equity':keep(discounted_equity),
                               'discounted_assets':keep(discounted_assets),
                               'discounted_liabilities':keep(discounted_liabilities),
                               'account_discounted_paths':{i:keep(x) for i,x in discounted_rows_now.items()},
                               'account_balance_paths':{i:keep(x) for i,x in rp.items()},
                               'account_p_i_paths':{i:keep(x) for i,x in p_i_rows_now.items()},
                               'remaining_principal_360':{b.spec.account_id:(keep(b.principal) if b.t0_split_available else None) for b in books},
                               'remaining_interest_360':{b.spec.account_id:(keep(b.interest_plan) if b.t0_split_available else None) for b in books},
                               'remaining_total_cashflows_360':{b.spec.account_id:keep(b.cashflows) for b in books}}
                              if t==0 else None),
                   'movements':{k:keep(v) for k,v in move.items()},
                   'account_settlement':{i:{
                       'matured_principal':keep(matured_principal[i]),
                       'matured_cashflow':keep(matured_cashflow[i]),
                       # Settlement cashflow is the contractual principal+interest
                       # amount; account-code sign belongs to balance-sheet/movement
                       # presentation, not this decomposition.
                       'matured_interest':keep(matured_interest[i]),
                       'ledger_cash_movement':keep(((-1 if i.startswith('S02') else 1) *
                                                     (matured_principal[i]+matured_interest[i]))),
                       'automatic_rollover_principal':keep(rolled[i]),
                       'added_principal':keep(added_principal[i]),
                       'added_cashflow':keep(added_cashflow[i]),
                   } for i in ids},
                   'executed_actions':executed,
                   'prev':prev_snapshot,
                # Expose the maturity settlement components alongside prev so
                # diagnostics can reconcile each account's cash contribution.
                'maturity_settlement':{
                    i:{
                        'matured_principal':keep(matured_principal[i]),
                        'matured_interest':keep(matured_interest[i]),
                        'matured_cashflow':keep(matured_principal[i]+matured_interest[i]),
                        'ledger_cash_movement':keep(((-1 if i.startswith('S02') else 1) *
                                                     (matured_principal[i]+matured_interest[i]))),
                        'automatic_rollover_principal':keep(rolled[i]),
                    } for i in ids
                },
                   'automatic_rollover_pricing':automatic_rollover_pricing,
                   'decision':decision_snapshot if t<=n_steps else None,
                   'post':post,
                   'account_snapshot':({
                       b.spec.account_id:{
                           'remaining_total_cashflows_360':keep(b.cashflows),
                           'remaining_principal_360':(keep(b.principal) if b.t0_split_available else None),
                           'remaining_interest_360':(keep(b.interest_plan) if b.t0_split_available else None),
                           'principal_balance':keep(
                               provenance[b.spec.account_id].sum((1,2))
                               if provenance is not None else b.principal.sum(-1)),
                           'balance':keep(rp[b.spec.account_id]),
            'p_i':keep(b.cashflows.sum(-1) if b.t0_split_available else b.balance),
                           'discounted_value':keep(discounted_rows_now[b.spec.account_id]),
                   } for b in books} if not track_grad and not training_mode else {})}
            yield month_result
        return {'initial_equity':initial_equity,'initial_assets':initial_assets,
                'final_equity':(balance_equity_path[-1] if valuation_basis=='current_balance' else
                                p_i_totals['equity'][-1] if valuation_basis=='p_i' else
                                discounted_totals_path['equity'][-1]),
                'valuation_basis':valuation_basis,
                'principal_coverage':'identified T0 and new-business principal plans',
                'interest_coverage':'separate T0 and new-business interest plans; no T0 repricing',
                't0_issuance_terms':issuance,
                't0_original_principal_weights_65':{i:keep(original_bucket_weights(value))
                    for i,value in (original_principal_weights_65 or {}).items()},
                't0_decision_terms':{i:tuple(sorted(v)) for i,v in decision_terms.items()},
                'interest_sign':'income positive, expense negative; month 0 has no elapsed interval',
                'interest_mode':'t0_embedded_new_contracts',
                'actions':actions,'movements':(None if training_mode else [
                    {'dividend':-value} for value in dividend_rows]),'terminal_books':books,
                'terminal_original_principal_65':({i:keep(value.sum(-1)) for i,value in provenance.items()}
                                                  if provenance is not None else None),
                'dividend_config':dividends,
                'dividend_paths':torch.stack(dividend_rows,1),
                'state12_path':torch.stack(states,1) if states is not None else None,
                **({
                    'equity_p_i_path':torch.stack(p_i_totals['equity'],1),
                    'equity_balance_path':torch.stack(balance_equity_path,1),
                    'equity_discounted_path':torch.stack(discounted_totals_path['equity'],1),
                    'equity_valuation_path':(torch.stack(balance_equity_path,1) if valuation_basis=='current_balance' else
                        torch.stack(p_i_totals['equity'],1) if valuation_basis=='p_i' else
                        torch.stack(discounted_totals_path['equity'],1)),
                    'assets_discounted_path':torch.stack(discounted_totals_path['assets'],1),
                    'liabilities_discounted_path':torch.stack(discounted_totals_path['liabilities'],1),
                } if training_mode else {
                    **{k+'_path':torch.stack(v,1) for k,v in paths.items()},
                    'account_balance_paths':{i:torch.stack(v,1) for i,v in rows.items()},
                    'account_p_i_paths':{i:torch.stack(v,1) for i,v in p_i_rows.items()},
                    'assets_p_i_path':torch.stack(p_i_totals['assets'],1),
                    'liabilities_p_i_path':torch.stack(p_i_totals['liabilities'],1),
                    'equity_p_i_path':torch.stack(p_i_totals['equity'],1),
                    'equity_balance_path':torch.stack(balance_equity_path,1),
                    'equity_discounted_path':torch.stack(discounted_totals_path['equity'],1),
                    'assets_discounted_path':torch.stack(discounted_totals_path['assets'],1),
                    'liabilities_discounted_path':torch.stack(discounted_totals_path['liabilities'],1),
                    'equity_valuation_path':(torch.stack(balance_equity_path,1) if valuation_basis=='current_balance' else
                        torch.stack(p_i_totals['equity'],1) if valuation_basis=='p_i' else
                        torch.stack(discounted_totals_path['equity'],1)),
                    'account_principal_paths':{i:torch.stack(v,1) for i,v in principals.items()},
                    'account_interest_paths':{i:torch.stack(v,1) for i,v in interest_paths.items()},
                    'account_t0_receipts_paths':{i:torch.stack(v,1) for i,v in t0_receipts.items()},
                    'account_rollover_paths':{i:torch.stack(v,1) for i,v in rollover_paths.items()},
                })}

class AccountEngine:
    """Initialized ledger; month 0 is emitted as state and actions begin at month 1.

    Rows follow decision_account_ids, columns follow the 65 source buckets.
    Model actions run from month 1 through H; terminal settlement follows month H.
    """
    def __init__(self,books,market_paths,prepared=None,**inputs):
        if 'decide' in inputs:
            raise ValueError('Execution engine accepts outputs, not decision providers')
        if 'n_steps' not in inputs:
            raise ValueError('Explicit n_steps from account configuration required')
        self.decision_account_ids=tuple(b.spec.account_id for b in books if b.spec.group in ('B','K'))
        self.batch_size=books[0].principal.shape[0]
        self.ref=books[0].principal
        self.track_grad=inputs.get('track_grad',False)
        self.result=None;self.terminal_output=None;self.failed=False
        self.initial_output=None
        self._inputs=inputs
        self._prepared=prepared
        self.original_principal_weights_65={code:value.detach().clone()
            for code,value in inputs.pop('original_principal_weights_65',{}).items()}
        self._market_paths=market_paths
        self._steps=_account_engine_steps(books,market_paths,
            original_principal_weights_65=self.original_principal_weights_65,
            _prepared=self._prepared,**inputs)
        with torch.set_grad_enabled(self.track_grad):
            first=next(self._steps)
            if not isinstance(first,dict) or first.get('month')!=0:
                raise RuntimeError('Account ledger must emit the preprocessed T0 state first')
            self.initial_output=first
            self.decision=next(self._steps)
            if not isinstance(self.decision,Decision) or self.decision.month!=1:
                raise RuntimeError('First model decision must occur at month 1')

    def run_account_engine(self,model_output):
        """Execute [M,12,65] or its equivalent [M,780] flat representation."""
        if self.result is not None or self.failed:
            raise ValueError('Engine is completed or failed; initialize a new engine')
        count=len(self.decision_account_ids)
        if not isinstance(model_output,torch.Tensor):
            raise ValueError('Model output must be a tensor')
        if model_output.shape==(self.batch_size,count*BUCKET_COUNT):
            model_output=model_output.reshape(self.batch_size,count,BUCKET_COUNT)
        if model_output.shape!=(self.batch_size,count,BUCKET_COUNT):
            raise ValueError('Model output must have shape [M,decision_accounts,65] or [M,decision_accounts*65]')
        if model_output.dtype!=self.ref.dtype or model_output.device!=self.ref.device:
            raise ValueError('Model output dtype/device mismatch')
        if not torch.isfinite(model_output).all() or (model_output<0).any():
            raise ValueError('Model output must contain finite nonnegative principal amounts')
        actions={code:model_output[:,i,:] for i,code in enumerate(self.decision_account_ids)}
        try:
            with torch.set_grad_enabled(self.track_grad):
                output=self._steps.send(actions)
                try:
                    following=next(self._steps)
                except StopIteration as completed:
                    self.result=completed.value
                    self.decision=None
                    return output
                if isinstance(following,Decision):
                    self.decision=following
                else:
                    self.terminal_output=following
                    try:
                        next(self._steps)
                    except StopIteration as completed:
                        self.result=completed.value
                        self.decision=None
                return output
        except Exception:
            self.failed=True
            self._steps.close()
            raise

    def close(self):
        self._steps.close()
        self.failed=True


def pack_account_actions(output,account_ids,ref):
    """Explicit adapter for providers that return account-keyed amounts."""
    if isinstance(output,torch.Tensor):return output
    if not isinstance(output,dict) or set(output)!=set(account_ids):
        raise ValueError('Decision must return every and only B/K leaf account')
    if not account_ids:return ref.new_zeros((ref.shape[0],0,BUCKET_COUNT))
    return torch.stack([output[code] for code in account_ids],1)


def run_account_rollout(books,market_paths,*,decide,on_month=None,prepared=None,**inputs):
    """Run the model from month 1 while emitting the preprocessed T0 state."""
    engine=AccountEngine(books,market_paths,prepared=prepared,**inputs)
    try:
        if on_month is not None:
            on_month(engine.initial_output)
        while engine.result is None:
            with torch.set_grad_enabled(engine.track_grad):
                output=decide(engine.decision)
                month=engine.run_account_engine(pack_account_actions(output,engine.decision_account_ids,engine.ref))
                if on_month is not None:on_month(month)
        return engine.result
    finally:
        engine.close()


