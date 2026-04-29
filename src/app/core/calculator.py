from src.app.core.api import Features


class Calculator:
    def calc_amount(
        self,
        proba: float,
        features: Features,
    ) -> int:
        """
        Функция принимает на вход вероятность дефолта и признаки
        и расчитывает одобренную сумму.
        """
        amount = self._calc_base_amount(proba)
        amount += self._calc_amount_by_income(features.income)
        amount += self._calc_age_amount(features.age)
        amount += self._calc_extra_source_amount(features.ext_source_1,
                                                 features.ext_source_2,
                                                 features.ext_source_3)
        # Увеличиваем одобряемую сумму от наличия авто или недвижимости.
        car_bonus_amount = 20000
        realty_bonus_amount = 30000
        if features.flag_own_car == 1:
            amount += car_bonus_amount
        if features.flag_own_realty == 1:
            amount += realty_bonus_amount
        # Изменяем одобренную сумму на основании рабочего стажа клиента.
        # Значение нормированы c помощью StandardScaler
        # (среднее = 0, стандартное отклонение = 1).
        # Те у кого стаж меньше среднего (< 0) - снижение суммы.
        # У кого стаж больше среднего (> 0) - повышение суммы.
        exp_bonus_amount = 20000
        match features.work_exp:
            case float(exp) if exp < 0:
                amount -= exp_bonus_amount
            case float(exp) if exp > 0:
                amount += exp_bonus_amount
        return amount

    def _calc_base_amount(self, proba: float):
        """
        На основании групп определённых в ДЗ 7,
        определяем базовую одобренную сумму в зависимости от пробы.
        Проба < 0.05 - лучшая группа клиентов, наибольшая сумму (300k).
        Проба > 0.05, и < 0.11 - менее стабильная группа (200k).
        Проба > 0.11 - наиболее рискованная группа,наименьшуая сумма (100k).
        """
        base_amount = 100000
        upper_threshold = 0.05
        lower_threshold = 0.11
        match proba:
            case float(proba) if proba < upper_threshold:
                return 3 * base_amount
            case float(proba) if (upper_threshold <= proba) and (
                    proba < lower_threshold):
                return 2 * base_amount
            case float(proba) if lower_threshold <= proba:
                return base_amount

    def _calc_amount_by_income(self, income: float):
        """
        Изменяем одобренную сумму в зависимости от заработка клиента.
        Значения дохода нормированы с помощью StandardScaler (среднее = 0,
        стандартное отклонение = 1), поэтому все у кого доход > 1, получают большую
        добавку к сумме, т.к. их доход превышает средний на 1 стандартное отклонение.
        Те у кого доход в диапазоне от -0.5 до 1 имеют хороший доход
        (превышающий средний, или немного меньший) и получают небольшую добавку.
        Если доход меньше -1 (сильно ниже среднего), их сумма слегка уменьшается.
        """
        income_bonus_amount = 15000
        match income:
            case float(income) if income >= 1:
                return 10 * income_bonus_amount
            case float(income) if (income < 1) and (income >= float(-0.5)):
                return 5 * income_bonus_amount
            case float(income) if income < -1:
                return -income_bonus_amount
            case _:
                return 0

    def _calc_extra_source_amount(
            self,
            ext1: float,
            ext2: float,
            ext3: float):
        """
        Изменяем одобренную сумму на основании данных из внешних источников.
        Если хотя бы в одном из источников значение выше 0.55 увеличиваем сумму.
        Трешхолд в 0.55 взят на основании метрик из ДЗ 7, где среднее значение
        этих данных в лучшей группе клиентов превышает данное значение,
        а в остальных группах оно ниже этого трешхолда.
        """
        ext_good_border = 0.55
        ext_bad_border = 0.25
        ext_bonus_amount = 50000
        ext_minus_amount = -20000
        if float(max(ext1, ext2, ext3)) > ext_good_border:
            return ext_bonus_amount
        elif min((ext for ext in (ext1, ext2, ext3) if ext != 0),
                 default=1.0) < ext_bad_border:
            return ext_minus_amount
        else:
            return 0

    def _calc_age_amount(self, age):
        """
        Изменяем одобренную сумму в зависимости от возраста клиента.
        Возраст нормирован, слишком молодые (< -1.3) и слишком возрастные (> 1.3)
        получают уменьшение суммы. Данные масштабированы с помощью StandardScaler
        (среднее = 0, стандартное отклонение = 1). Трешхолд 1.3 взят на основании того
        что в не масштабированных данных среднее = 43, отклонение = 12.
        Таким образом диапазон <-1.3 == <27; >1.3 == >60.
        Люди попадающие в данные диапазоны либо слишком молоды (студенты,
        люди без стабильного заработка), либо близки к пенсионному возрасту.
        Те у кого возраст в диапазоне от -0.5 до 0.5 (от 37 лет до 49)
        получают прибавку, т.к. это наиболее стабильный возраст
        """
        age_bad_boundary = 1.3
        age_good_boundary = 0.5
        age_bonus_amount = 25000
        match age:
            case float(age) if (age <= -age_bad_boundary) or (
                    age >= age_bad_boundary):
                return -age_bonus_amount
            case float(age) if (age >= -age_good_boundary) and (
                    age <= age_good_boundary):
                return age_bonus_amount
            case _:
                return 0
