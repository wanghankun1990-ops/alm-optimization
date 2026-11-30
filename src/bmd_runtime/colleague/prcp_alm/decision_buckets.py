"""65 source action buckets; long-year labels represent monthly intervals."""
import torch

BUCKET_COUNT=65
DECISION_BUCKETS=tuple(range(1,61))+(120,180,240,300,360)
BUCKET_LABELS=tuple(f'{m}M' for m in range(1,61))+('10Y','15Y','20Y','25Y','30Y')
RANGES=tuple((m-1,m) for m in range(1,61))+((60,120),(120,180),(180,240),(240,300),(300,360))

def representative_tenor_months(ref):
    """Return the market and pricing tenor for each bucket, in months."""
    tenors=[end for _,end in RANGES]
    return torch.tensor(tenors,dtype=torch.long,device=ref.device)

def bucket_indexes(months):
    # The first 60 buckets are exact monthly tenors. Long buckets cover
    # (60,120], (120,180], ..., (300,360] months.
    if (months<1).any() or (months>360).any():
        raise ValueError('Monthly maturities must be within 1..360')
    short_bounds=torch.arange(1,60,device=months.device)
    long_bounds=torch.tensor((120,180,240,300,360),device=months.device)
    short_bucket=torch.bucketize(months-1,short_bounds,right=True)
    # Long intervals are (60,120], (120,180], etc., so compare the
    # one-based maturity month directly with their right endpoints.
    long_bucket=60+torch.bucketize(months,long_bounds,right=False)
    return torch.where(months<=60,short_bucket,long_bucket).clamp(max=BUCKET_COUNT-1)

def representative_tenor_indexes(months):
    """Map each monthly contract maturity to its bucket representative tenor."""
    return representative_tenor_months(months)[bucket_indexes(months)]-1

def decision_bucket_config():
    return {'labels':list(BUCKET_LABELS),'month_ranges':[[a+1,b] for a,b in RANGES],
            'long_bucket_allocation':'uniform_monthly_contract_principal'}

def expansion_matrix(ref):
    matrix=ref.new_zeros((BUCKET_COUNT,360))
    for i,(start,end) in enumerate(RANGES):matrix[i,start:end]=1/(end-start)
    return matrix

def bucket_totals(monthly):
    return torch.stack([monthly[...,start:end].sum(-1) for start,end in RANGES],-1)

def original_bucket_weights(original):
    if original.shape[-1]==BUCKET_COUNT:
        buckets=original
    else:
        buckets=bucket_totals(original)
    total=buckets.sum(-1,keepdim=True)
    safe_total=total.clamp_min(torch.finfo(buckets.dtype).tiny)
    return torch.where(total>0,buckets/safe_total,torch.zeros_like(buckets))
