from __future__ import annotations

"""Four rule indicators from explicit account amounts and DeltaEVE PV inputs."""
from pathlib import Path
from collections.abc import Mapping
import torch
from ._cache import read_json
from prcp_alm.market_tenors import extend_market_tenors

THIRD_PARTY_PARAMS_PATH = Path(__file__).with_name('engine_params_real.json')
EQUITY_CODE = 'S030000000000'
DELTA_EVE_SCENARIOS = ('parallel_up', 'parallel_down', 'steepener', 'flattener', 'short_up', 'short_down')


def calculate_lcr_nsfr_indicators(amounts_by_code: Mapping[str, torch.Tensor]):
    """Calculate LCR and NSFR from explicit current account balances."""
    if not isinstance(amounts_by_code, Mapping) or not amounts_by_code:
        raise ValueError('Expected a nonempty account-code dictionary')
    parameters = read_json(THIRD_PARTY_PARAMS_PATH)
    reference = next(iter(amounts_by_code.values()))
    if (not isinstance(reference, torch.Tensor) or reference.ndim != 1 or
            not reference.is_floating_point()):
        raise ValueError('Account amounts must be floating scenario vectors')

    totals = {name: torch.zeros_like(reference)
              for name in ('hqla', 'outflow', 'inflow', 'asf', 'rsf')}
    for code, rule in parameters.items():
        if not rule.get('is_leaf', False) or code not in amounts_by_code:
            continue
        value = _vector(amounts_by_code[code], reference, 'Account ' + code)
        positive = value.clamp_min(0.0)
        if rule.get('lcr_num'):
            totals['hqla'] += positive * _third_party_number(rule.get('lcr_num_coef'))
        if rule.get('lcr_den'):
            coef = abs(_third_party_number(rule.get('lcr_den_coef')))
            if rule.get('lcr_op') == '+':
                totals['outflow'] += positive * coef
            elif rule.get('lcr_op') == '-':
                totals['inflow'] += positive * coef
        if rule.get('nsfr_asf'):
            totals['asf'] += value * _third_party_number(rule.get('nsfr_asf_coef'))
        if rule.get('nsfr_rsf'):
            totals['rsf'] += value * _third_party_number(rule.get('nsfr_rsf_coef'))

    net_outflow = totals['outflow'] - torch.minimum(
        totals['inflow'], totals['outflow'] * 0.75)
    lcr = torch.where(net_outflow > 0,
                      totals['hqla'] / net_outflow.clamp_min(1e-12),
                      torch.zeros_like(net_outflow))
    nsfr = torch.where(totals['rsf'] > 0,
                       totals['asf'] / totals['rsf'].clamp_min(1e-12),
                       torch.zeros_like(totals['rsf']))
    config=read_json(Path(__file__).with_name('indicator_config.json'))
    lcr_adjustment=float(config['lcr_final_adjustment_factor'])
    nsfr_adjustment=float(config['nsfr_final_adjustment_factor'])
    if not torch.isfinite(torch.tensor(lcr_adjustment)) or lcr_adjustment <= 0:
        raise ValueError('lcr_final_adjustment_factor must be positive and finite')
    if not torch.isfinite(torch.tensor(nsfr_adjustment)) or nsfr_adjustment <= 0:
        raise ValueError('nsfr_final_adjustment_factor must be positive and finite')
    lcr=lcr*lcr_adjustment
    nsfr=nsfr*nsfr_adjustment
    return {'LCR': lcr, 'NSFR': nsfr}


def delta_eve_from_cashflows(cashflows_by_code: Mapping[str, torch.Tensor], *,
                             sides_by_code: Mapping[str, str],
                             cet1_capital: torch.Tensor,
                             market_curve: torch.Tensor):
    """Calculate third-party six-shock EVE in parallel over scenario batches.

    Assets take full shocks and liabilities take beta shocks. The returned
    DeltaEVE amounts are normalized by supplied capital in the KPI layer.
    """
    if not isinstance(cashflows_by_code, Mapping) or set(cashflows_by_code) != set(sides_by_code):
        raise ValueError('Cashflows and asset/liability side mappings must match')
    if not cashflows_by_code:
        raise ValueError('Explicit cashflows are required for DeltaEVE')
    ref = cet1_capital
    if not isinstance(ref, torch.Tensor) or ref.ndim != 1 or (ref <= 0).any():
        raise ValueError('Positive CET1 scenario vector required')
    if (not isinstance(market_curve,torch.Tensor) or market_curve.ndim!=2 or
            market_curve.shape[0]!=ref.shape[0] or market_curve.dtype!=ref.dtype or
            market_curve.device!=ref.device or not torch.isfinite(market_curve).all()):
        raise ValueError('As-of Treasury curve must be finite [scenario, tenor] matching CET1')
    if market_curve.shape[1] not in (180,360):
        raise ValueError('As-of Treasury curve must contain 180 or 360 monthly tenors')
    market_curve=extend_market_tenors(market_curve[:,None,:],360)[:,0,:]
    count=market_curve.shape[1]
    base=market_curve
    beta=1.0
    months=torch.arange(1,count+1,dtype=ref.dtype,device=ref.device)
    short=months.le(12)
    long_offset=((months-12).clamp_min(0)/12*0.01).clamp(max=0.01)
    asset_curves={
        'base':base,
        'parallel_up':base+0.025,
        'parallel_down':(base-0.025).clamp_min(0),
        'steepener':base+long_offset,
        'flattener':base+torch.where(short,-0.01,0.0),
        'short_up':base+torch.where(short,0.025,0.0),
        'short_down':(base-torch.where(short,0.025,0.0)).clamp_min(0),
    }
    liability_curves={name:base+(curve-base)*beta for name,curve in asset_curves.items()}
    months=torch.arange(1,count+1,dtype=ref.dtype,device=ref.device)
    names=tuple(asset_curves)
    asset_curve_tensor=torch.stack([asset_curves[name] for name in names],dim=0)
    liab_curve_tensor=torch.stack([liability_curves[name] for name in names],dim=0)
    asset_discount=(1.0+asset_curve_tensor).pow(-months[None,None,:]/12.0)
    liab_discount=(1.0+liab_curve_tensor).pow(-months[None,None,:]/12.0)
    asset_flows=torch.zeros((ref.shape[0],count),dtype=ref.dtype,device=ref.device)
    liab_flows=torch.zeros_like(asset_flows)
    for code, flows in cashflows_by_code.items():
        if sides_by_code[code] not in ('asset', 'liab'):
            raise ValueError('Each account side must be asset or liab: ' + code)
        if (not isinstance(flows, torch.Tensor) or flows.ndim != 2 or
                flows.shape != (ref.shape[0], count) or flows.dtype != ref.dtype or
                flows.device != ref.device or not torch.isfinite(flows).all()):
            raise ValueError('Cashflow grid mismatch: ' + code)
        if sides_by_code[code]=='asset': asset_flows=asset_flows+flows
        else: liab_flows=liab_flows+flows
    pv_assets=(asset_flows.unsqueeze(0)*asset_discount).sum(-1)
    pv_liabs=(liab_flows.unsqueeze(0)*liab_discount).sum(-1)
    eve_tensor=pv_assets-pv_liabs
    eve={name:eve_tensor[i] for i,name in enumerate(names)}
    base_eve=eve['base']
    result={name:eve[name]-base_eve for name in DELTA_EVE_SCENARIOS}
    result['_base_eve']=base_eve
    result['_cet1_capital']=ref
    return result


def delta_eve_intermediate_details(cashflows_by_code: Mapping[str, torch.Tensor], *,
        sides_by_code: Mapping[str, str], market_curve: torch.Tensor,
        cet1_capital: torch.Tensor):
    """Return auditable T0 PV and shock contributions using the EVE formula."""
    if not isinstance(cashflows_by_code, Mapping) or set(cashflows_by_code) != set(sides_by_code):
        raise ValueError('Cashflows and asset/liability side mappings must match')
    if not cashflows_by_code:
        raise ValueError('Explicit cashflows are required for DeltaEVE')
    if (not isinstance(market_curve, torch.Tensor) or market_curve.ndim != 2 or
            market_curve.shape[1] not in (180, 360) or not torch.isfinite(market_curve).all()):
        raise ValueError('As-of Treasury curve must contain finite [scenario, 180|360] values')
    curve = extend_market_tenors(market_curve[:, None, :], 360)[:, 0, :]
    count = curve.shape[1]
    if (not isinstance(cet1_capital,torch.Tensor) or cet1_capital.shape!=(curve.shape[0],)
            or cet1_capital.dtype!=curve.dtype or cet1_capital.device!=curve.device
            or not torch.isfinite(cet1_capital).all() or (cet1_capital<=0).any()):
        raise ValueError('Positive CET1 capital vector matching DeltaEVE scenarios required')
    months = torch.arange(1, count + 1, dtype=curve.dtype, device=curve.device)
    short = months.le(12)
    long_offset = ((months - 12).clamp_min(0) / 12 * 0.01).clamp(max=0.01)
    asset_curves = {
        'base': curve,
        'parallel_up': curve + 0.025,
        'parallel_down': (curve - 0.025).clamp_min(0),
        'steepener': curve + long_offset,
        'flattener': curve + torch.where(short, -0.01, 0.0),
        'short_up': curve + torch.where(short, 0.025, 0.0),
        'short_down': (curve - torch.where(short, 0.025, 0.0)).clamp_min(0),
    }
    beta = 1.0
    liability_curves = {name: curve + (shock - curve) * beta
                        for name, shock in asset_curves.items()}
    names = tuple(asset_curves)
    discount = {
        'asset': torch.stack([asset_curves[n] for n in names], dim=0).add(1).pow(-months[None, None, :] / 12),
        'liab': torch.stack([liability_curves[n] for n in names], dim=0).add(1).pow(-months[None, None, :] / 12),
    }
    account_pvs = {}
    asset_pvs = {n: torch.zeros(curve.shape[0], dtype=curve.dtype, device=curve.device) for n in names}
    liab_pvs = {n: torch.zeros_like(next(iter(asset_pvs.values()))) for n in names}
    for code, flows in cashflows_by_code.items():
        side = sides_by_code[code]
        if side not in ('asset', 'liab'):
            raise ValueError('Each account side must be asset or liab: ' + code)
        if (not isinstance(flows, torch.Tensor) or flows.shape != curve.shape or
                flows.dtype != curve.dtype or flows.device != curve.device or not torch.isfinite(flows).all()):
            raise ValueError('Cashflow grid mismatch: ' + code)
        pvs = (discount[side] * flows.unsqueeze(0)).sum(-1)
        account_pvs[code] = pvs
        target = asset_pvs if side == 'asset' else liab_pvs
        for i, name in enumerate(names):
            target[name] = target[name] + pvs[i]
    base_eve = asset_pvs['base'] - liab_pvs['base']
    scenarios = {}
    for name in DELTA_EVE_SCENARIOS:
        shock_eve = asset_pvs[name] - liab_pvs[name]
        delta = shock_eve - base_eve
        ratio = (delta.abs() / cet1_capital.abs().clamp_min(1e-6) *
                 float(read_json(Path(__file__).with_name('indicator_config.json'))['eve_result_multiplier']))
        scenarios[name] = {
            'asset_pv_mean': asset_pvs[name].mean().item(),
            'liability_pv_mean': liab_pvs[name].mean().item(),
            'net_eve_mean': shock_eve.mean().item(),
            'delta_eve_mean': delta.mean().item(),
            'abs_delta_eve_mean': delta.abs().mean().item(),
            'eve_ratio_mean': ratio.mean().item(),
            'eve_ratio_max': ratio.max().item(),
        }
    per_account = []
    for code, pvs in account_pvs.items():
        side = sides_by_code[code]
        base_pv = pvs[names.index('base')]
        pv_items = {name: pvs[i] for i, name in enumerate(names)}
        per_account.append({
            'account_code': code,
            'side': side,
            'cashflow_sum_mean': cashflows_by_code[code].sum(-1).mean().item(),
            'base_pv_mean': base_pv.mean().item(),
            'scenario_pv_mean': {name: pv_items[name].mean().item() for name in DELTA_EVE_SCENARIOS},
            'scenario_delta_pv_mean': {
                name: ((pv_items[name] - base_pv).mean().item() if side == 'asset'
                       else -(pv_items[name] - base_pv).mean().item())
                for name in DELTA_EVE_SCENARIOS},
        })
    ratio_by_scenario = torch.stack([
        ((asset_pvs[n] - liab_pvs[n]) - base_eve).abs() /
        cet1_capital.abs().clamp_min(1e-6) for n in DELTA_EVE_SCENARIOS])
    eve_ratio = ratio_by_scenario.max(dim=0).values * float(
        read_json(Path(__file__).with_name('indicator_config.json'))['eve_result_multiplier'])
    multiplier=float(read_json(Path(__file__).with_name('indicator_config.json'))['eve_result_multiplier'])
    production = delta_eve_from_cashflows(
        cashflows_by_code, sides_by_code=sides_by_code,
        cet1_capital=cet1_capital, market_curve=market_curve)
    production_ratio = (torch.stack([production[n].abs() for n in DELTA_EVE_SCENARIOS]).max(dim=0).values /
                        cet1_capital.abs().clamp_min(1e-6) * float(
                            read_json(Path(__file__).with_name('indicator_config.json'))['eve_result_multiplier']))
    if not torch.allclose(eve_ratio, production_ratio, rtol=1e-10, atol=1e-10):
        raise RuntimeError('EVE diagnostic does not match production calculation')
    return {
        'scenario_aggregation': 'mean across supplied scenarios',
        # Account-engine amounts are stored in CNY millions. Ratios are
        # dimensionless and are unchanged by this scale.
        'amount_unit': 'CNY millions',
        'discounting': 'DF=1/(1+r)^(month/12), annual compounding',
        'liability_shock_beta': beta,
        'formula': 'max(abs(shocked net PV - base net PV)) / CET1 capital',
        'base': {
            'asset_pv_mean': asset_pvs['base'].mean().item(),
            'liability_pv_mean': liab_pvs['base'].mean().item(),
            'net_eve_mean': base_eve.mean().item(),
            'net_eve_abs_mean': base_eve.abs().mean().item(),
            'net_eve_min': base_eve.min().item(),
            'net_eve_max': base_eve.max().item(),
        },
        'scenarios': scenarios,
        'first_scenario': {
            'scenario_index': 0,
            'base_net_eve': float(base_eve[0].item()),
            'scenario_delta_eve': {name: float((((asset_pvs[name]-liab_pvs[name])-base_eve)[0]).item())
                                   for name in DELTA_EVE_SCENARIOS},
            'scenario_ratio': {name: float(((((asset_pvs[name]-liab_pvs[name])-base_eve).abs() /
                                  cet1_capital.abs().clamp_min(1e-6) * multiplier)[0]).item())
                               for name in DELTA_EVE_SCENARIOS},
            'final_eve_ratio': float(eve_ratio[0].item()),
        },
        'eve_ratio_mean': eve_ratio.mean().item(),
        'eve_ratio_min': eve_ratio.min().item(),
        'eve_ratio_max': eve_ratio.max().item(),
        'accounts': per_account,
    }


def calculate_workbook_indicators(amounts_by_code: Mapping[str, torch.Tensor], *,
        delta_eve_by_scenario: Mapping[str, torch.Tensor],
        lcr_nsfr_amounts_by_code: Mapping[str, torch.Tensor] | None = None):
    """Return LCR, NSFR, DeltaEVE and CET1 ratios.

    DeltaEVE inputs are shocked net PV minus base net PV after discounting
    account cash flows with the attached template's four shock curves.
    """
    if not isinstance(amounts_by_code, Mapping) or not amounts_by_code:
        raise ValueError('Expected a nonempty account-code dictionary')
    indicator_config=read_json(Path(__file__).with_name('indicator_config.json'))
    equity_multiplier = float(indicator_config['owner_equity_adjustment_factor'])
    car_rwa_multiplier = float(indicator_config['car_credit_rwa_denominator_multiplier'])
    car_numerator_factor = float(indicator_config['car_numerator_adjustment_factor'])
    if not torch.isfinite(torch.tensor(equity_multiplier)) or equity_multiplier <= 0:
        raise ValueError('owner_equity_adjustment_factor must be positive and finite')
    if not torch.isfinite(torch.tensor(car_rwa_multiplier)) or car_rwa_multiplier <= 0:
        raise ValueError('car_credit_rwa_denominator_multiplier must be positive and finite')
    if not torch.isfinite(torch.tensor(car_numerator_factor)) or car_numerator_factor <= 0:
        raise ValueError('car_numerator_adjustment_factor must be positive and finite')
    if EQUITY_CODE in amounts_by_code:
        amounts_by_code = dict(amounts_by_code)
        amounts_by_code[EQUITY_CODE] = amounts_by_code[EQUITY_CODE] * equity_multiplier
    if lcr_nsfr_amounts_by_code is not None and EQUITY_CODE in lcr_nsfr_amounts_by_code:
        lcr_nsfr_amounts_by_code = dict(lcr_nsfr_amounts_by_code)
        lcr_nsfr_amounts_by_code[EQUITY_CODE] = (
            lcr_nsfr_amounts_by_code[EQUITY_CODE] * equity_multiplier)
    third_party = read_json(THIRD_PARTY_PARAMS_PATH)
    reference = next(iter(amounts_by_code.values()))
    if (not isinstance(reference, torch.Tensor) or reference.ndim != 1 or
            not reference.is_floating_point()):
        raise ValueError('Account amounts must be floating scenario vectors')

    def amount(code):
        if code not in amounts_by_code:
            raise ValueError('Missing account-book code: ' + code)
        return _vector(amounts_by_code[code], reference, 'Account ' + code)

    totals = {'car_credit_rwa': torch.zeros_like(reference)}
    # One parameter lookup per leaf, then broadcast coefficients over scenarios.
    for code, p in third_party.items():
        if not p.get('is_leaf', False):
            continue
        if code not in amounts_by_code:
            continue
        value=amount(code)
        positive=value.clamp_min(0.0)
        rwa_w=_third_party_number(p.get('rwa_w'))
        if rwa_w>0 and p.get('rwa_cat')=='信用':
            totals['car_credit_rwa'] += positive*rwa_w
    liquidity_indicators = calculate_lcr_nsfr_indicators(
        amounts_by_code if lcr_nsfr_amounts_by_code is None else lcr_nsfr_amounts_by_code)
    # CAR numerator is the current owner-equity balance. If the consolidated
    # equity row is absent, use its explicit component rows (the equity
    # numerator categories) supplied by the account book/configuration.
    if EQUITY_CODE in amounts_by_code:
        equity = amount(EQUITY_CODE)
    else:
        equity = torch.zeros_like(reference)
        for code, rule in third_party.items():
            if (rule.get('is_leaf') and rule.get('cet1_cat') == '分子'
                    and code in amounts_by_code):
                equity = equity + amount(code) * _third_party_number(rule.get('cet1_coef'), 1.0)
    # Only credit RWA is included in the denominator for this project.
    total_rwa=totals['car_credit_rwa']
    no_rwa=total_rwa<=0
    if (not isinstance(delta_eve_by_scenario, Mapping) or
            not set(DELTA_EVE_SCENARIOS).issubset(delta_eve_by_scenario) or
            '_base_eve' not in delta_eve_by_scenario or
            '_cet1_capital' not in delta_eve_by_scenario):
        raise ValueError('Six DeltaEVE scenarios, base EVE and CET1 capital are required')
    delta_eve = torch.stack([_vector(delta_eve_by_scenario[name], reference, 'DeltaEVE ' + name)
                             for name in DELTA_EVE_SCENARIOS])
    car_denominator=(total_rwa*car_rwa_multiplier).clamp_min(1e-12)
    car_ratio=torch.where(no_rwa,torch.zeros_like(equity),
                          equity*car_numerator_factor/car_denominator)
    eve_denominator=_vector(delta_eve_by_scenario['_cet1_capital'],reference,'CET1 capital')
    return {**liquidity_indicators,
            'EVE':(delta_eve.abs().max(dim=0).values/eve_denominator.abs().clamp_min(1e-6) *
                   float(read_json(Path(__file__).with_name('indicator_config.json'))['eve_result_multiplier'])),
            'CAR':car_ratio}


def indicator_intermediate_details(amounts_by_code: Mapping[str, torch.Tensor], *,
                                   cash_account_code=None):
    """Return mean per-account LCR, NSFR and CAR contributions for diagnostics."""
    amounts_by_code=dict(amounts_by_code)
    # Monthly training diagnostics receive the same score-input envelope as the
    # KPI provider. Unwrap its account ledger and add cash explicitly; otherwise
    # the diagnostic would inspect only metadata such as ``equity`` and report
    # a false zero credit RWA while production KPIs use the full account book.
    if isinstance(amounts_by_code.get('account_balance_paths'), Mapping):
        score_input=amounts_by_code
        if 'valuation_basis' in score_input:
            basis=score_input['valuation_basis']
        else:
            from prcp_alm.accounts import resolve_valuation_basis
            basis=resolve_valuation_basis()
        source_key={'current_balance':'account_balance_paths','p_i':'account_p_i_paths',
                    'discounted_value':'account_discounted_paths'}.get(basis)
        if source_key is None:
            raise ValueError('Unsupported diagnostic valuation_basis: '+str(basis))
        source=score_input[source_key]
        amounts_by_code=dict(source)
        if not isinstance(cash_account_code,str) or not cash_account_code:
            raise ValueError('Explicit cash account code required for monthly diagnostics')
        if isinstance(score_input.get('cash'),torch.Tensor):
            amounts_by_code[cash_account_code]=score_input['cash']
        equity_key={'current_balance':'equity','p_i':'p_i_equity',
                    'discounted_value':'discounted_equity'}[basis]
        equity=score_input.get(equity_key)
        if isinstance(equity,torch.Tensor):
            amounts_by_code[EQUITY_CODE]=equity
    if EQUITY_CODE not in amounts_by_code and isinstance(amounts_by_code.get('equity'),torch.Tensor):
        amounts_by_code[EQUITY_CODE]=amounts_by_code['equity']
    config=read_json(Path(__file__).with_name('indicator_config.json'))
    lcr_adjustment=float(config['lcr_final_adjustment_factor'])
    params=read_json(THIRD_PARTY_PARAMS_PATH)
    equity_multiplier=float(config['owner_equity_adjustment_factor'])
    car_num_factor=float(config['car_numerator_adjustment_factor'])
    car_rwa_factor=float(config['car_credit_rwa_denominator_multiplier'])
    equity_raw_value=amounts_by_code.get(EQUITY_CODE)
    if not isinstance(equity_raw_value,torch.Tensor):
        raise ValueError('Diagnostic amounts must include owner equity by account code or equity field')
    equity_raw=equity_raw_value.detach().double().mean().item()
    if not torch.isfinite(torch.tensor(lcr_adjustment)) or lcr_adjustment <= 0:
        raise ValueError('lcr_final_adjustment_factor must be positive and finite')
    equity_adjusted_value=equity_raw_value*equity_multiplier
    rows=[]
    credit_rwa_accounts=[]
    totals={k:0.0 for k in ('hqla','outflow','inflow','asf','rsf','credit_rwa')}
    for code,rule in params.items():
        if not rule.get('is_leaf') or code not in amounts_by_code:
            continue
        raw_value=amounts_by_code[code].detach().double().mean().item()
        # The production indicator path adjusts owner equity before calculating
        # ASF. Keep the reported balance_mean raw, while applying the adjusted
        # amount only to its indicator contributions.
        value_tensor=equity_adjusted_value if code==EQUITY_CODE else amounts_by_code[code]
        value=value_tensor.detach().double().mean().item()
        positive=max(value,0.0)
        hqla=positive*_third_party_number(rule.get('lcr_num_coef')) if rule.get('lcr_num') else 0.0
        coef=abs(_third_party_number(rule.get('lcr_den_coef')))
        outflow=positive*coef if rule.get('lcr_den') and rule.get('lcr_op')=='+' else 0.0
        inflow=positive*coef if rule.get('lcr_den') and rule.get('lcr_op')=='-' else 0.0
        asf=value*_third_party_number(rule.get('nsfr_asf_coef')) if rule.get('nsfr_asf') else 0.0
        rsf=value*_third_party_number(rule.get('nsfr_rsf_coef')) if rule.get('nsfr_rsf') else 0.0
        rwa=(positive*_third_party_number(rule.get('rwa_w'))
             if rule.get('rwa_cat')=='信用' and _third_party_number(rule.get('rwa_w'))>0 else 0.0)
        if rule.get('rwa_cat')=='信用' and _third_party_number(rule.get('rwa_w'))>0:
            credit_rwa_accounts.append({
                'account_code':code,
                'balance_mean':raw_value,
                'rwa_w':_third_party_number(rule.get('rwa_w')),
                'credit_rwa_mean':rwa,
            })
        for k,v in (('hqla',hqla),('outflow',outflow),('inflow',inflow),('asf',asf),('rsf',rsf),('credit_rwa',rwa)):
            totals[k]+=v
        if any((hqla,outflow,inflow,asf,rsf,rwa)):
            rows.append({'account_code':code,'balance_mean':raw_value,'lcr_hqla':hqla,
                'lcr_outflow':outflow,'lcr_inflow':inflow,'nsfr_asf':asf,
                'nsfr_rsf':rsf,'car_credit_rwa':rwa})
    equity_adjusted=equity_adjusted_value.detach().double().mean().item()
    net_outflow=totals['outflow']-min(totals['inflow'],totals['outflow']*.75)
    nsfr_raw=totals['asf']/totals['rsf'] if totals['rsf'] else 0.0
    rwa_den=totals['credit_rwa']*car_rwa_factor
    # Inputs to this diagnostic are account-engine balances in CNY millions.
    return {'scenario_aggregation':'mean across supplied scenarios','amount_unit':'CNY millions',
        'accounts':rows,'credit_rwa_accounts':credit_rwa_accounts,
        'input_account_codes':sorted(amounts_by_code),
        'totals':{**totals,'net_lcr_outflow':net_outflow,
        'equity_raw':equity_raw,'equity_adjusted':equity_adjusted,
        'nsfr_final_adjustment_factor':float(config['nsfr_final_adjustment_factor']),
        'nsfr_raw':nsfr_raw,'nsfr_final':nsfr_raw*float(config['nsfr_final_adjustment_factor']),
        'car_equity_multiplier':equity_multiplier,'car_numerator_factor':car_num_factor,
        'car_numerator':equity_adjusted*car_num_factor,'car_rwa_multiplier':car_rwa_factor,
        'car_denominator':rwa_den,'car_ratio':equity_adjusted*car_num_factor/rwa_den if rwa_den else 0.0,
        'lcr_hqla':totals['hqla'],'lcr_adjustment_factor':lcr_adjustment,
        'lcr_raw':totals['hqla']/net_outflow if net_outflow else 0.0,
        'lcr_ratio':(totals['hqla']/net_outflow*lcr_adjustment) if net_outflow else 0.0}}


def _third_party_number(value, default=0.0):
    try:
        result=float(value)
    except (TypeError,ValueError):
        return default
    return result if torch.isfinite(torch.tensor(result)).item() else default


def calculate_rollout_workbook_indicators(result, *, cash_account_code, market_curve,
                                          valuation_basis=None):
    """Calculate terminal workbook KPIs directly from an account rollout.

    The 35 modeled leaf balances and their remaining contractual cashflows come
    from the rollout. Cash and equity come from the same terminal ledger state.
    All CAR inputs come from the account ledger and its computed equity.
    """
    books=result.get('terminal_books')
    if not books or not isinstance(cash_account_code,str) or not cash_account_code:
        raise ValueError('Terminal books and explicit cash account code required')
    final_equity=result.get('final_equity')
    cash_path=result.get('cash_path')
    if not isinstance(final_equity,torch.Tensor) or not isinstance(cash_path,torch.Tensor):
        raise ValueError('Terminal equity and cash paths required')
    reference=final_equity
    curve=extend_market_tenors(market_curve[:,None,:],360)[:,0,:]
    tenor_indexes=torch.tensor(list(range(1,61))+[120,180,240,300,360],dtype=torch.long,device=reference.device)
    tenor_years=tenor_indexes.to(dtype=reference.dtype)/12.0
    discount=(1.0+curve[:,tenor_indexes-1]).pow(-tenor_years)
    if valuation_basis is None:
        valuation_basis=result.get('valuation_basis')
    if valuation_basis is None:
        from prcp_alm.accounts import resolve_valuation_basis
        valuation_basis=resolve_valuation_basis()
    if valuation_basis not in ('current_balance','p_i','discounted_value'):
        raise ValueError('Unsupported indicator valuation_basis: '+str(valuation_basis))
    amounts={}
    ranges=[(i,i+1) for i in range(60)]+[(60,120),(120,180),(180,240),(240,300),(300,360)]
    monthly_cashflows=torch.stack([
        book.cashflows if book.spec.interest_enabled else torch.zeros_like(book.cashflows)
        for book in books],dim=1)
    bucket_matrix=torch.cat((monthly_cashflows[...,:60],
        monthly_cashflows[...,60:].reshape(monthly_cashflows.shape[0],len(books),5,60).sum(-1)),dim=-1)
    discounted_matrix=(bucket_matrix*discount[:,None,:]).sum(-1)
    for i,book in enumerate(books):
        if valuation_basis=='current_balance': value=book.balance
        elif valuation_basis=='p_i':
            value=book.cashflows.sum(-1) if book.t0_split_available else book.balance
        elif not book.spec.interest_enabled: value=book.balance
        else: value=discounted_matrix[:,i]
        amounts[book.spec.account_id]=value
    amounts[cash_account_code]=_vector(cash_path[:,-1],reference,'terminal cash')
    assets=cash_path[:,-1].clone();liabilities=torch.zeros_like(assets)
    for book in books:
        if book.spec.group in ('B','R','O'): assets+=amounts[book.spec.account_id]
        else: liabilities+=amounts[book.spec.account_id]
    amounts[EQUITY_CODE]=assets-liabilities

    cashflows={book.spec.account_id:book.cashflows for book in books}
    sides={book.spec.account_id:('asset' if book.spec.group in ('B','R','O') else 'liab')
           for book in books}
    # EVE keeps its pre-existing capital denominator based on undiscounted p_i.
    eve_amounts={book.spec.account_id:book.cashflows.sum(-1) for book in books}
    eve_amounts[cash_account_code]=amounts[cash_account_code]
    eve_equity=eve_amounts[cash_account_code].clone()
    for book in books:
        value=eve_amounts[book.spec.account_id]
        eve_equity=eve_equity+value if book.spec.group in ('B','R','O') else eve_equity-value
    eve_amounts[EQUITY_CODE]=eve_equity
    capital=_capital_seed(eve_amounts)
    delta=delta_eve_from_cashflows(cashflows,sides_by_code=sides,
                                   cet1_capital=capital,market_curve=market_curve)
    return calculate_workbook_indicators(amounts,delta_eve_by_scenario=delta)


def calculate_monthly_rollout_workbook_indicators(month_result, *, cash_account_code,
        sides_by_code, market_curve, valuation_basis=None):
    """Calculate the four rule KPIs from one month's post-settlement ledger state."""
    post=month_result.get('post')
    if valuation_basis is None:
        from prcp_alm.accounts import resolve_valuation_basis
        valuation_basis=resolve_valuation_basis()
    if not isinstance(post,Mapping):
        raise ValueError('Monthly KPI calculation requires an explicit post-state')
    balances=post.get('account_balance_paths')
    p_i=post.get('account_p_i_paths')
    cashflows=post.get('cashflows_360')
    if not isinstance(p_i,Mapping) or not isinstance(cashflows,Mapping) or set(p_i)!=set(cashflows):
        raise ValueError('Post-state p_i amounts and cashflows must have matching account codes')
    if set(p_i)!=set(sides_by_code):
        raise ValueError('Post-state account sides must explicitly match modeled account codes')
    discounted=post.get('account_discounted_paths')
    if not isinstance(discounted,Mapping) or set(discounted)!=set(p_i):
        raise ValueError('Post-state discounted account values must match p_i accounts')
    if valuation_basis not in ('current_balance','p_i','discounted_value'):
        raise ValueError('Unsupported indicator valuation_basis: '+str(valuation_basis))
    amounts=dict({'current_balance':balances,'p_i':p_i,
                  'discounted_value':discounted}[valuation_basis])
    amounts[cash_account_code]=post['cash']
    if not all(isinstance(post.get(key),torch.Tensor) for key in
               ('discounted_assets','discounted_liabilities','discounted_equity')):
        raise ValueError('Post-state discounted balance sheet values are required')
    amounts[EQUITY_CODE]=post[{'current_balance':'equity','p_i':'p_i_equity',
                               'discounted_value':'discounted_equity'}[valuation_basis]]
    # Keep EVE's existing cashflow calculation and CET1 denominator on p_i.
    eve_amounts=dict(p_i)
    eve_amounts[cash_account_code]=post['cash']
    eve_amounts[EQUITY_CODE]=post['p_i_equity']
    capital=_capital_seed(eve_amounts)
    delta=delta_eve_from_cashflows(cashflows,sides_by_code=sides_by_code,
                                   cet1_capital=capital,market_curve=market_curve)
    return calculate_workbook_indicators(amounts,delta_eve_by_scenario=delta)


def calculate_cet1_capital(amounts_by_code: Mapping[str,torch.Tensor]):
    """Calculate net core capital using third-party account parameters."""
    rules=read_json(THIRD_PARTY_PARAMS_PATH)
    if not isinstance(amounts_by_code,Mapping) or not amounts_by_code:
        raise ValueError('Expected account-code amounts for CET1 capital')
    reference=next(iter(amounts_by_code.values()))
    capital=torch.zeros_like(reference)
    deduction=torch.zeros_like(reference)
    for code,rule in rules.items():
        if not rule.get('is_leaf',False) or code not in amounts_by_code:
            continue
        value=_vector(amounts_by_code[code],reference,'CET1 account '+code)
        coef=_third_party_number(rule.get('cet1_coef'),1.0)
        if rule.get('cet1_cat')=='分子': capital=capital+value*coef
        elif rule.get('cet1_cat')=='扣减': deduction=deduction+value*coef
    if not bool((capital!=0).any()) and EQUITY_CODE in amounts_by_code:
        capital=_vector(amounts_by_code[EQUITY_CODE],reference,'CET1 equity')
    net=capital-deduction
    if (net<=0).any():
        raise ValueError('CET1 capital must be positive')
    return net


def _capital_seed(amounts_by_code):
    """Return the account pipeline's positive CET1 capital denominator for EVE."""
    if EQUITY_CODE in amounts_by_code:
        return amounts_by_code[EQUITY_CODE].abs().clamp_min(1.0)
    return calculate_cet1_capital(amounts_by_code)


def calculate_workbook_roe(amounts_by_code: Mapping[str, torch.Tensor]):
    """ROE needs monthly balance and NII inputs absent from the four-KPI interface."""
    raise NotImplementedError('Third-party ROE requires the 12-month balance matrix and NII engine inputs')


def _vector(value, reference, label):
    if (not isinstance(value,torch.Tensor) or value.shape!=reference.shape or
            value.dtype!=reference.dtype or value.device!=reference.device or
            not torch.isfinite(value).all()):
        raise ValueError('Invalid ' + label + ' scenario vector')
    return value
