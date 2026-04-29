from src.app.core.api import Features
from src.app.core.calculator import Calculator
import pytest


@pytest.mark.parametrize(
    (
        'proba',
        'income',
        'age',
        'ext1',
        'ext2',
        'ext3',
        'flag_car',
        'flag_realty',
        'work_exp',
        'expected_amount',
    ),
    [
        pytest.param(
            0.04,  # base amount = 300k
            1.2,  # +150k for big income
            0.5,  # +25k efficient age
            0.6,
            0.5,
            0.4,  # +50k for good ext score
            1,  # +20k for having car
            1,  # +30k for having realty
            0.2,  # +20k for big work exp
            595000,  # expected amount
            id='low base + all max bonuses',
        ),
        pytest.param(
            0.01,  # base amount = 300k
            0.3,  # +75k for above avg income
            0.8,  # +0 for age
            0.4,
            0.4,
            0.4,  # +0 for ext score
            0,  # +0 for having car
            1,  # +30k for having realty
            -0.5,  # -20k for small work exp
            385000,  # expected amount
            id='low base; + good income, realty; - small work_exp',
        ),
        pytest.param(
            0.049,  # base amount = 300k
            -1.3,  # -15k for small income
            -1.5,  # -25k for young age
            0.4,
            0.4,
            0.4,  # +0 for ext score
            0,  # +0 for having car
            0,  # +0 for having realty
            -0.5,  # -20k for small work exp
            240000,  # expected amount
            id='low base; - small work_exp, small income, young age',
        ),
        pytest.param(
            0.038,  # base amount = 300k
            -0.6,  # +0 for avg income
            -0.6,  # +0 for avg age
            0.4,
            0.4,
            0.4,  # +0 for ext score
            0,  # +0 for having car
            0,  # +0 for having realty
            -0.5,  # -20k for small work exp
            280000,  # expected amount
            id='low base;- small work_exp',
        ),
        pytest.param(
            0.044,  # base amount = 300k
            0.6,  # +75k for above avg income
            -0.6,  # +0 for avg age
            0.25,
            0.1,
            0.3,  # -20k for bad ext score
            1,  # +20k for having car
            0,  # +0 for having realty
            -0.5,  # -20k for small work exp
            355000,  # expected amount
            id='low base; + good income, car; - small work_exp, bad ext score',
        ),
        pytest.param(
            0.001,  # base amount = 300k
            0.6,  # +75k for above avg income
            0.6,  # +0 for avg age
            0.25,
            0.1,
            0.3,  # -20k for bad ext score
            1,  # +20k for having car
            1,  # +30k for having realty
            0.5,  # +20k for small work exp
            425000,  # expected amount
            id='low base; + good income, car, realty, work_exp; - bad ext score',
        ),
        pytest.param(
            0.009,  # base amount = 300k
            1.5,  # +150k for above avg income
            0.3,  # +25k for avg age
            0,
            0.22,
            0,  # -20k for bad ext score
            1,  # +20k for having car
            1,  # +30k for having realty
            -0.8,  # -20k for small work exp
            485000,  # expected amount
            id='low base; + big income, car, realty, age; - bad ext score, work_exp',
        ),
    ]
)
def test_calc_amount(
        proba: float,
        income: float,
        age: float,
        ext1: float,
        ext2: float,
        ext3: float,
        flag_car: int,
        flag_realty: int,
        work_exp: float,
        expected_amount: int,
) -> None:
    features = Features(
        income=income,
        age=age,
        ext_source_1=ext1,
        ext_source_2=ext2,
        ext_source_3=ext3,
        flag_own_car=flag_car,
        flag_own_realty=flag_realty,
        work_exp=work_exp,
    )
    calculator = Calculator()
    assert calculator.calc_amount(
        proba=proba,
        features=features,
    ) == expected_amount
