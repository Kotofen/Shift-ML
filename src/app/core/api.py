from dataclasses import dataclass
from enum import Enum, auto


class ScoringDecision(Enum):
    """Возможные решения модели."""
    ACCEPTED = auto()
    DECLINED = auto()


@dataclass
class ScoringResult:
    """Класс, содержащий результаты скоринга."""
    decision: ScoringDecision
    amount: int
    threshold: float
    proba: float


@dataclass
class Features:
    """13 фич использующихся в модели."""
    income: float = 0
    annuity: float = 0
    credit_amount: float = 0
    gender: str = 'XNA'
    cnt_children: float = 0
    age: float = 0
    work_exp: float = 0
    region_rating: float = 0
    flag_own_car: int = 0
    flag_own_realty: int = 0
    ext_source_1: float = 0
    ext_source_2: float = 0
    ext_source_3: float = 0
