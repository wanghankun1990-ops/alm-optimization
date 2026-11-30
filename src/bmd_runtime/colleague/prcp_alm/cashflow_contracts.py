"""Immutable T0 receipts; new contracts compound annually and pay at maturity."""
import torch
from .decision_buckets import (BUCKET_COUNT,DECISION_BUCKETS,expansion_matrix,
                               bucket_indexes,representative_tenor_indexes,
                               representative_tenor_months)

def _annual_compound_payment_factor(rate,months,dtype):
    """Annual compounding with simple-interest accrual for a fractional final year."""
    years=torch.div(months,12,rounding_mode='floor').to(dtype=dtype)[None,:]
    remaining_months=torch.remainder(months,12).to(dtype=dtype)[None,:]
    full_year_factor=torch.pow(1+rate,years)
    stub_factor=1+rate*(remaining_months/12.0)
    return full_year_factor*stub_factor

def contract_templates(curve,months,spread_bps_65,interest_enabled=True):
    """Compatibility dense view used by callers needing explicit cashflow grids."""
    months=torch.as_tensor(months,dtype=torch.long,device=curve.device)
    payments=contract_payment_factors(curve,months,spread_bps_65,interest_enabled)
    result=curve.new_zeros((curve.shape[0],len(months),curve.shape[-1]))
    return result.scatter(2,(months-1)[None,:,None].expand(curve.shape[0],-1,1),payments[:,:,None])

def contract_payment_factors(curve,months,spread_bps_65,interest_enabled=True):
    """Unit-principal maturity payment using annual compounding."""
    months=torch.as_tensor(months,dtype=torch.long,device=curve.device)
    if months.ndim!=1 or months.numel()==0 or (months<1).any() or (months>curve.shape[-1]).any():
        raise ValueError('Contract maturities must fit the supplied monthly curve')
    if interest_enabled:
        spreads=torch.as_tensor(spread_bps_65,dtype=curve.dtype,device=curve.device)
        if spreads.shape!=(BUCKET_COUNT,):
            raise ValueError('Expected 65 tenor spreads')
        indexes=bucket_indexes(months)
        representative_months=representative_tenor_indexes(months)+1
        rate=curve.index_select(1,representative_months-1)+spreads[indexes][None,:]/10000.0
        payments=_annual_compound_payment_factor(rate,representative_months,curve.dtype)
    else:
        payments=torch.ones((curve.shape[0],len(months)),dtype=curve.dtype,device=curve.device)
    if not torch.isfinite(payments).all() or (payments<0).any():
        raise ValueError('New contract maturity payment must be finite and nonnegative')
    # Bullet contracts pay only at maturity; retain just the diagonal values.
    result=curve.new_zeros((curve.shape[0],curve.shape[-1]))
    return result.scatter(1,(months-1)[None,:].expand(curve.shape[0],-1),payments)

def _payments_from_market_rates(market_rates,months,spread_bps_65,interest_enabled):
    """Apply account terms to market rates gathered once for all accounts."""
    if interest_enabled:
        representative_months=representative_tenor_indexes(months)+1
        spreads=torch.as_tensor(spread_bps_65,dtype=market_rates.dtype,device=market_rates.device)
        if spreads.shape!=(BUCKET_COUNT,):
            raise ValueError('Expected 65 tenor spreads')
        indexes=bucket_indexes(months)
        market_indexes=representative_tenor_indexes(months)
        rate=market_rates.index_select(1,market_indexes)+spreads[indexes][None,:]/10000.0
        values=_annual_compound_payment_factor(rate,representative_months,market_rates.dtype)
    else:
        values=torch.ones_like(market_rates)
    if not torch.isfinite(values).all() or (values<0).any():
        raise ValueError('New contract maturity payment must be finite and nonnegative')
    return values

def _account_payments(market_rates,months,spec):
    """Price each monthly maturity with its corresponding one of 65 tenor spreads."""
    if not spec.interest_enabled:
        return torch.ones_like(market_rates)
    indexes=bucket_indexes(months)
    market_indexes=representative_tenor_indexes(months)
    spreads=torch.as_tensor(spec.spread_bps_65,dtype=market_rates.dtype,device=market_rates.device)[indexes]
    representative_months=market_indexes+1
    rate=market_rates.index_select(1,market_indexes)+spreads[None,:]/10000.0
    values=_annual_compound_payment_factor(rate,representative_months,market_rates.dtype)
    if not torch.isfinite(values).all() or (values<0).any():
        raise ValueError('New contract maturity payment must be finite and nonnegative')
    return values

def prepare_templates(books,market):
    """Precompute terms and rates; no action amounts or future revaluation."""
    result={}
    # Calculate all scenario/month unit maturity payments together.
    times=market.shape[1];batch=market.shape[0]
    curves=market.transpose(0,1).reshape(-1,market.shape[-1])
    months=torch.arange(1,361,dtype=torch.long,device=curves.device)
    bucket_to_month=expansion_matrix(curves)
    # All accounts use the same market scenarios and maturities. Gather this
    # market-dependent term once, then apply each account's spread separately.
    market_indexes=representative_tenor_indexes(months)
    market_rates=curves.index_select(1,market_indexes)
    # Keep automatic-contract annual rates directly from each scenario/month
    # curve; do not recover rates by inverting rounded payment factors.
    market_by_time=market.transpose(0,1)
    monthly_market_rates=market_by_time.index_select(2,market_indexes)
    for book in books:
        if book.spec.group in ('B','K'):
            payments=_account_payments(market_rates,months,book.spec)
            eligible=torch.ones_like(payments,dtype=torch.bool)
            if book.spec.group=='B':
                # For a unit-price bullet, both admission rules reduce to
                # nonnegative interest and net receipts >= face value.
                eligible=payments>=1
            # The old implementation saved normalized [scenario,65,360]
            # allocations for every month. Since executed=action*fraction,
            # multiplying by normalized allocation cancels fraction exactly:
            # action * fraction * (bucket * eligible / fraction)
            #   = action * bucket * eligible.
            # Keep only the compact per-month eligibility mask and its
            # 65-bucket admitted fractions; ledger applies the matrix on use.
            fraction=eligible.to(curves.dtype) @ bucket_to_month.transpose(0,1)
            result[book.spec.account_id]=dict(months=DECISION_BUCKETS,
                payments=list(payments.reshape(times,batch,360).unbind(0)),
                eligible=list(eligible.reshape(times,batch,360).unbind(0)),
                eligible_fraction=list(fraction.reshape(times,batch,BUCKET_COUNT).unbind(0)),
                bucket_to_month=bucket_to_month)
            continue
        payments=_account_payments(market_rates,months,book.spec).reshape(times,batch,360)
        monthly_weights=book.original_tenor_weights_65@bucket_to_month
        if book.spec.interest_enabled:
            indexes=bucket_indexes(months)
            spreads_65=torch.as_tensor(book.spec.spread_bps_65,dtype=market.dtype,
                                       device=market.device)/10000.0
            annual_rates=monthly_market_rates+spreads_65[indexes][None,None,:]
        else:
            annual_rates=torch.zeros_like(monthly_market_rates)
        result[book.spec.account_id]=dict(months=months,
            weights=monthly_weights,
            payments=list(payments.unbind(0)),
            market_rates=list(monthly_market_rates.unbind(0)),
            interest_rates=list(annual_rates.unbind(0)))
    return result

def age(value):return torch.cat((value[:,1:],torch.zeros_like(value[:,:1])),-1)

def _age_with_receipt(value):
    """Shift a monthly schedule once while also returning its first receipt."""
    return value[:,0], torch.cat((value[:,1:],torch.zeros_like(value[:,:1])),-1)

def add_contracts(principal,cashflows,amounts,template):
    return principal+amounts,cashflows+amounts*template['payments']

def prepare_automatic_plans(books,templates,horizon,reserve_rule=None):
    """Independent automatic accounts: complete plans before any policy call."""
    plans={}
    reserve_code=(reserve_rule or {}).get('reserve_account_code')
    for book in books:
        if book.spec.group in ('B','K'):continue
        code=book.spec.account_id;template=templates[code]
        if code==reserve_code:continue
        p=book.principal.clone();cf=book.cashflows.clone()
        opening_balance=book.balance.clone()
        interest_schedule=book.interest_plan.clone() if book.t0_split_available else None
        known=torch.zeros_like(cf);t0=cf.clone();steps=[]
        sign=-1 if book.spec.group=='S' else 1
        monthly_growth_rate=book.spec.business_growth_rate_annual*(1.0/12.0)
        for t in range(1,horizon+1):
            receipt,aged_cf=_age_with_receipt(cf)
            interest_amount=(sign*interest_schedule[:,0] if interest_schedule is not None
                             else sign*(known[:,0]-p[:,0]))
            t0_receipt=sign*t0[:,0]
            # Rollover starts from maturing principal. Growth is a monthly
            # share of the fixed year-opening balance, excluding interest.
            amount=(torch.zeros_like(receipt) if book.spec.zero_t0_account else
                    p[:,0]+opening_balance*monthly_growth_rate)
            if (amount<0).any():raise ValueError('Negative rollover requires disposal rule')
            added=amount[:,None]*template['weights']
            # Price each contract with annual compounding and simple accrual
            # for any remaining fraction of a year.
            months=template['months'].to(dtype=added.dtype,device=added.device)
            pricing_months=representative_tenor_months(months).to(dtype=added.dtype,device=added.device)
            # Convert one representative tenor per bucket to a monthly grid,
            # matching the 360-column principal and interest-rate schedules.
            pricing_months=pricing_months[bucket_indexes(months)]
            payment_factor=_annual_compound_payment_factor(
                template['interest_rates'][t],pricing_months,added.dtype)
            added_cf=added*payment_factor
            added_interest=added_cf-added
            p=age(p)+added
            # Keep total cashflows reconciled to principal plus the explicitly
            # calculated interest plan; do not append principal-only payments.
            cf=aged_cf+added_cf
            # Automatic templates already allocate directly to monthly terms.
            added_principal=added
            if interest_schedule is not None:
                interest_schedule=age(interest_schedule)+added_interest
            known=age(known)+added_cf
            _,t0= _age_with_receipt(t0)
            steps.append(dict(principal=p,cashflows=cf,interest=interest_amount,
                interest_plan=interest_schedule,
                t0_receipt=t0_receipt,rollover=amount,cash_delta=sign*receipt-sign*amount,
                rollover_principal_by_month=added,
                rollover_interest_by_month=added_interest,
                rollover_market_rate=template['market_rates'][t],
                rollover_annual_rate=template['interest_rates'][t]))
        plans[code]=steps
    if reserve_rule is not None:
        reserve_code=reserve_rule['reserve_account_code']
        deposit_codes=tuple(reserve_rule['deposit_account_codes'])
        if any(code not in plans for code in deposit_codes):
            raise ValueError('Reserve rule requires its reserve account and all four deposit accounts')
        reserve_book=next(book for book in books if book.spec.account_id==reserve_code)
        if not reserve_book.t0_split_available:
            raise ValueError('Reserve rollover requires identified T0 principal and interest plans')
        template=templates[reserve_code]
        p=reserve_book.principal.clone();ip=reserve_book.interest_plan.clone();cf=reserve_book.cashflows.clone();t0_cf=cf.clone()
        reserve_steps=[];ratio=float(reserve_rule['principal_ratio']);annual=float(reserve_rule['annual_interest_rate'])
        monthly_interest_rate=annual*(1.0/12.0)
        if not 0<=ratio<=1 or not torch.isfinite(p.new_tensor(annual)):
            raise ValueError('Invalid explicit reserve ratio or annual rate')
        sign=1 if reserve_book.spec.group!='S' else -1
        for t in range(1,horizon+1):
            receipt=p[:,0].clone();t0_receipt=sign*t0_cf[:,0].clone()
            p=age(p);ip=age(ip)
            t0_cf=age(t0_cf)
            outstanding=p.sum(-1)
            deposit_principal=sum(plans[code][t-1]['principal'].sum(-1) for code in deposit_codes)
            target=ratio*deposit_principal
            # The reserve rule is a minimum balance: retain existing reserves
            # and add only enough principal to cover any shortfall.
            amount=(target-outstanding).clamp_min(0.0)
            added=amount[:,None]*template['weights']
            # Reserve templates also use the full monthly maturity grid.
            added_p=added
            # Reserve interest is paid monthly on the outstanding reserve
            # principal, including new principal placed this month.
            monthly_interest=monthly_interest_rate*(outstanding+amount)
            # Month-t interest is paid in cash now. Keep only the existing
            # post-aging schedule and future coupons on newly added reserves.
            ip=ip.clone()
            if ip.shape[1]:
                ip[:,0]=0.0
            future_added_i=added*monthly_interest_rate
            p=p+added_p
            ip=ip+future_added_i
            cf=p+ip
            reserve_steps.append(dict(principal=p,cashflows=cf,interest_plan=ip,
                interest=sign*monthly_interest,t0_receipt=t0_receipt,
                rollover=amount,cash_delta=sign*(receipt-amount+monthly_interest)))
        plans[reserve_code]=reserve_steps
    return plans

