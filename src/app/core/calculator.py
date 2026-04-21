from src.app.core.api import Features


class Calculator:
    def calc_amount(
        self,
        proba: float,
        features: Features,
    ) -> int:
        """Функция принимает на вход вероятность дефолта и признаки и расчитывает одобренную сумму."""
        amount = 0
        # На основании групп определённых в ДЗ 7, определяем базовую одобренную сумму в зависимости от пробы
        match proba:
            case float(n) if n < 0.05:
                amount += 300000
            case float(n) if (0.05 <= n) and (n < 0.11):
                amount += 200000
            case float(n) if 0.11 <= n:
                amount += 100000
        # Изменяем одобренную сумму в зависимости от заработка клиента
        # Значения дохода нормированы, поэтому все у кого > 1, получают большую добавку к сумме
        # Те у кого доход в диапазоне от -0.5 до 1 имеют хороший доход и получают небольшую добавку
        # У кого доход меньше -1 имеют низкий доход и их сумма слегка уменьшается
        match features.income:
            case float(n) if n >= 1:
                amount += 150000
            case float(n) if (n < 1) and (n >= -0.5):
                amount += 75000
            case float(n) if n < -1:
                amount -= 15000
        # Изменяем одобренную сумму в зависимости от возраста клиента
        # Возраст нормирован, слишком молодые (< -1.3) и слишком возрастные (> 1.3) получают уменьшение суммы
        # Те у кого возраст в диапазоне от -0.5 до 0.5 получают прибавку
        match features.age:
            case int(n) if (n <= -1.3) or (n >= 1.3):
                amount -= 25000
            case int(n) if (n >= -0.5) and (n <= 0.5):
                amount += 25000
        # Изменяем одобренную сумму на основании данных из внешних источников
        # Если хотя бы в одном из источников значение выше 0.55 увеличиваем сумму
        if max(features.ext_source_1, features.ext_source_2, features.ext_source_3) > 0.55:
            amount += 50000
        # Если среди ненулевых значений есть хотя бы одно меньше 0.25 уменьшаем сумму
        elif min(x for x in (features.ext_source_1, features.ext_source_2, features.ext_source_3) if x != 0) < 0.25:
            amount -= 20000
        # Увеличиваем одобряемую сумму в зависимости от наличия авто или недвижимости
        if features.flag_own_car == 1:
            amount += 20000
        if features.flag_own_realty == 1:
            amount += 30000
        # Изменяем одобренную сумму на основании рабочего стажа клиента
        # Значение нормированы, те у кого стаж < 0 - снижение суммы, у кого > 0 - повышение суммы
        match features.work_exp:
            case int(n) if n < 0:
                amount -= 20000
            case int(n) if n > 0:
                amount += 20000
        return amount
