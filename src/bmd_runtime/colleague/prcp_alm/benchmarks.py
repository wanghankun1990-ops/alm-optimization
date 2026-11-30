"""Account-layout adaptations of paper BM^E, BM^C and BM^D benchmarks."""
import torch
from torch import nn

from .decision_buckets import BUCKET_COUNT, DECISION_BUCKETS, original_bucket_weights


class _PaperBenchmark(nn.Module):
    """Decision scale = next-period maturity + learned excess scale."""
    def __init__(self, books, horizon_months, *, mode):
        super().__init__()
        if type(horizon_months) is not int or horizon_months < 1:
            raise ValueError('Positive horizon_months required')
        selected=[b for b in books if b.spec.group in ('B','K')]
        if not selected:
            raise ValueError('At least one B/K decision account is required')
        self.account_ids=tuple(b.spec.account_id for b in selected)
        self.groups=tuple(b.spec.group for b in selected)
        self.horizon_months=horizon_months
        self.mode=mode
        masks=[]; initial=[]
        for book in selected:
            weights=original_bucket_weights(book.original_tenor_weights_65)
            if not torch.allclose(weights,weights[:1].expand_as(weights)):
                raise ValueError('T0 eligible buckets must be scenario invariant')
            weights=weights[0].detach()
            mask=weights>0
            expected=tuple(DECISION_BUCKETS[i] for i in torch.where(mask)[0].tolist())
            if tuple(book.spec.decision_buckets)!=expected:
                raise ValueError('Decision terms must equal configured T0 eligible terms')
            masks.append(mask.nonzero().flatten())
            initial.append(weights[mask])
        self.bucket_indices=masks
        self.register_buffer('eligible_buckets',torch.stack([
            torch.nn.functional.one_hot(i,num_classes=BUCKET_COUNT).any(0) for i in masks]))
        rows=[]
        opening=[(b.principal[0].sum().detach().clamp(min=0)
                  if indices.numel() else b.principal.new_tensor(0.0))
                 for b,indices in zip(selected,masks)]
        group_totals={g:sum(v for v,group in zip(opening,self.groups) if group==g)
                      for g in ('B','K')}
        group_counts={g:sum(1 for indices,group in zip(masks,self.groups)
                            if group==g and indices.numel()) for g in ('B','K')}
        self.register_buffer('account_shares',torch.stack([
            (value/group_totals[group] if float(group_totals[group])>0 else
             value.new_tensor(1.0/group_counts[group]) if indices.numel() and group_counts[group]
             else value.new_tensor(0.0))
            for value,group,indices in zip(opening,self.groups,masks)]).double())
        for i,weights in zip(masks,initial):
            if mode=='bme':
                # Paper BME is equal allocation over available maturities.
                rows.append(torch.full((i.numel(),),1/max(1,i.numel()),dtype=torch.float64))
            else:
                # Initialize learned allocation from observed T0 proportions.
                rows.append(weights.double()/weights.sum().clamp_min(1e-30))
        self.allocation_logits=nn.ParameterList()
        for allocation,indices in zip(rows,masks):
            d=horizon_months if mode=='bmd' else 1
            logits=(allocation.clamp_min(1e-30).log().unsqueeze(0).expand(d,-1).clone()
                    if allocation.numel() else torch.empty((d,0),dtype=torch.float64))
            self.allocation_logits.append(nn.Parameter(logits,requires_grad=(mode!='bme')))
        # The paper has one shared investment scale and one shared financing
        # scale for BME/BMC; BMD has one of each at every decision month.
        d=horizon_months if mode=='bmd' else 1
        self.theta=nn.ParameterDict({g:nn.Parameter(torch.full((d,),1e-3,dtype=torch.float64))
                                     for g in ('B','K')})

    def forward(self, decision):
        if decision.horizon != self.horizon_months:
            raise ValueError('Benchmark horizon differs from account-engine horizon')
        if decision.maturing_principal is None:
            raise ValueError('Next-period maturing principal is required')
        rows=[]
        for i,(code,indices) in enumerate(zip(self.account_ids,self.bucket_indices)):
            if indices.numel()==0:
                rows.append(decision.curve.new_zeros((decision.curve.shape[0],BUCKET_COUNT)))
                continue
            # Engine decisions are numbered 1..horizon; model parameter rows
            # are indexed 0..horizon-1.
            idx=decision.month-1 if self.mode=='bmd' else 0
            alloc=torch.softmax(self.allocation_logits[i][idx],-1).to(decision.curve)
            theta=self.theta[self.groups[i]][idx if self.mode=='bmd' else 0].to(decision.curve)
            maturity=decision.maturing_principal[code].clamp(min=0)
            amount=torch.relu(maturity+theta*self.account_shares[i].to(decision.curve))
            if self.groups[i]=='B':
                # Preserve the account engine's cash solvency constraint.
                amount=torch.minimum(amount,decision.state12[:,0].clamp(min=0))
            vector=decision.curve.new_zeros((decision.curve.shape[0],BUCKET_COUNT))
            vector[:,indices]=amount[:,None]*alloc[None,:]
            rows.append(vector)
        return torch.stack(rows,dim=1)


class AccountBME(_PaperBenchmark):
    """Equal maturity allocation with shared learned excess scales."""
    def __init__(self,books,horizon_months):
        super().__init__(books,horizon_months,mode='bme')


class AccountBMC(_PaperBenchmark):
    """Learned maturity allocation shared across decision months."""
    def __init__(self,books,horizon_months):
        super().__init__(books,horizon_months,mode='bmc')


class AccountBMD(_PaperBenchmark):
    """Learned maturity allocation and excess scale by decision month."""
    def __init__(self,books,horizon_months):
        super().__init__(books,horizon_months,mode='bmd')
