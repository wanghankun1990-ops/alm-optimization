"""Explicit account identities, shared by input adapters without circular imports."""
TREASURY_BOND_PARENT='S010102010200'
MARKET_FINANCING_PARENT='S020102000000'
MARKET_FINANCING_LEAVES=(
    'S020102010100','S020102010200','S020102010300','S020102010400','S020102010500',
    'S020102020100','S020102020200','S020102020300','S020102020400')
CONTROLLED={**{f'S01010201020{i}':'B' for i in (1,2,3)},
            **{code:'K' for code in MARKET_FINANCING_LEAVES}}
CASH='S010103020100'
NONINTEREST_ACCOUNTS=frozenset({'S010103010000','S010103020200','S010203000000',CASH,'S030000000000'})

def account_interest_enabled(configuration):
    if 'interest_enabled' in configuration:
        raise ValueError('Remove interest_enabled; interest classification is fixed by account code')
    return configuration['account_code'] not in NONINTEREST_ACCOUNTS
