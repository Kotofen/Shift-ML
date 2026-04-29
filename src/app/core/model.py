from dataclasses import astuple
from catboost import CatBoostClassifier
from src.app.core.calculator import Calculator
from src.app.core.api import Features, ScoringResult, ScoringDecision


class DecisionModel(object):
    """Класс для моделей c расчетом proba и threshold."""
    # Трешхолд для определения отказа. Значение 0.175 получено в ДЗ 7, где все клиенты
    # С пробой выше 0.175 попали в 10 дециль - группа откзаников.
    _threshold = 0.175

    def __init__(self, model_path: str):
        """Создает объект класса."""
        self._model = CatBoostClassifier().load_model(model_path)
        self._calculator = Calculator()

    def get_scoring_result(self, features: Features) -> ScoringResult:
        """Возвращает объект ScoringResult с результатами скоринга."""
        proba = self._predict_proba(features)

        decision = ScoringDecision.DECLINED
        amount = 0
        if proba < self._threshold:
            amount = self._calculator.calc_amount(
                proba,
                features
            )
            decision = ScoringDecision.ACCEPTED

        return ScoringResult(
            decision=decision,
            amount=amount,
            threshold=self._threshold,
            proba=proba,
        )

    def _predict_proba(self, features: Features) -> float:
        """Определяет вероятность невозврата займа."""
        # важен порядок признаков для catboost
        data = list(astuple(features))
        proba = self._model.predict_proba([data])[:, 1][0]
        return proba
