"""Explicit zero new investment/financing comparison."""
def zero_new_business(d):
    """Explicit zero investment/financing decision only; loan/deposit rules still evolve."""
    count=sum(b.spec.group in ('B','K') for b in d.books)
    from .decision_buckets import BUCKET_COUNT
    return d.curve.new_zeros((d.curve.shape[0],count,BUCKET_COUNT))

