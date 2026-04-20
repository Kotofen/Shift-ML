import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.app.utils.db_work import DatabaseClient


def count_docs(data):
    """
    Функция для рассчёта кол-ва документов в наличии
    Args:
        data: Исходный датафрейм.
    Returns:
        doc_count: Series с суммарным кол-вом документов в наличии.
    """
    # Наличие документа хранится в столбцах начинающихся с "FLAG_DOCUMENT"
    doc_cols = data.columns[data.columns.str.startswith('flag_document')].tolist()
    # Получаем суммы значений всех столбцов начинающихся с "FLAG_DOCUMENT"
    doc_count = data[doc_cols].sum(axis=1)
    return doc_count


def count_full_house_info(data):
    """
    Функция для рассчёта полноты информации о доме
    Args:
        data: Исходный датафрейм.
    Returns:
        house_info: Series с бинарным значением полноты информации (<30 пропусков - 1, >30 - 0).
    """
    # Информация о доме хранится в столбцах оканичивающихся на "AVG", "MODE" и "MEDI"
    house_cols = data.columns[data.columns.str.endswith(('avg', 'mode', 'medi'))].tolist()
    # Cуммируем кол-во пропусков в нужных столбцах -> проверяем по условию -> переводим bool в int
    house_info = (data[house_cols].isnull().sum(axis=1) < 30).astype(int)
    return house_info


def count_age(data):
    """
    Функция для рассчёта возраста клиента
    Args:
        data: Исходный датафрейм.
    Returns:
        age: Series с возрастом клиентов.
    """
    # Переводим дни в года -> округляем в меньшую сторону -> переводим в int
    age = np.floor(-data['days_birth']/365.25).astype(int)
    return age


def count_id_age(data):
    """
    Функция для рассчёта возраста клиента
    Args:
        data: Исходный датафрейм.
    Returns:
        id_age: Series с информацией о том сколько лет назад был сменён документ.
    """
    # Переводим дни в года -> округляем в меньшую сторону -> переводим в int
    id_age = np.floor(-data['days_id_publish']/365.25).astype(int)
    return id_age


def get_age_of_id_swap(data):
    """
    Функция для рассчёта возраста в котором клиент сменил документ
    Args:
        data: Датафрейм с рассчитанными ранее возрастом клиента и документа.
    """
    data['swap_age'] = data['client_age'] - data['id_age']


def get_flag_id_swap_delay(data):
    """
    Функция определения факта задержки смены документа
    Args:
        data: Датафрейм с рассчитанными ранее возрастом смены документа.
    """
    # Определяем равен ли возраст смены 14, 20 или 45. ~ Даёт обратный результат команды isin
    data['id_swap_delay'] = (~data['swap_age'].isin([14, 20, 45])).astype(int)


def count_credit_part_of_income(data):
    """
    Функция для рассчёта того, какую часть от заработка составляет кредитный платёж
    Args:
        data: Исходный датафрейм.
    Returns:
        part_of_income: Series с информацией о том какую долю денег клиент отдаёт на займ.
    """
    # "amt_annuity" - ежегодный платёж по займу, "amt_income_total" - ежегодный заработок клиента
    part_of_income = data['amt_annuity'] / data['amt_income_total']
    return part_of_income


def count_avg_child_count(data):
    """
    Функция для рассчёта того, сколько в среднем приходится детей на взрослого в семье
    Args:
        data: Исходный датафрейм.
    Returns:
        avg_child: Series с информацией о среднем числе детей на взрослых в семье.
    """
    avg_child = data['cnt_children'] / (data['cnt_fam_members'] - data['cnt_children'])
    return avg_child


def count_income_per_child(data):
    """
    Функция для рассчёта cреднего дохода на ребенка
    Args:
        data: Исходный датафрейм.
    Returns:
        income_per_child: Series со средним доходом на ребёнка.
    """
    # Если кол-во детей > 0, считаем средний доход на ребёнка, если нет - NaN
    income_per_child = data['amt_income_total'].div(data['cnt_children']).where(data['cnt_children'] > 0)
    return income_per_child


def count_income_per_adult(data):
    """
    Функция для рассчёта cреднего дохода на взрослого
    Args:
        data: Исходный датафрейм.
    Returns:
        income_per_adult: Series со средним доходом на взрослого.
    """
    # Если кол-во взрослых > 0, считаем средний доход на взрослого, если нет - NaN
    income_per_adult = data['amt_income_total'].div(
        data['cnt_fam_members'] - data['cnt_children']).where((data['cnt_fam_members'] - data['cnt_children']) > 0)
    return income_per_adult


def count_weighted_sum(data):
    """
    Функция для взвешенного скора данных из внешних источников
    Args:
        data: Исходный датафрейм.
    Returns:
        weighted_sum: Series с взвешенным скором.
    """
    # Столбцы со скором из внешних источников начинаются с ext_source
    ext_columns = data.columns[data.columns.str.startswith('ext_source')].tolist()
    # Веса рассчитаём путём определения корреляции с целевой переменной
    correlations = data[ext_columns].corrwith(data['target'], numeric_only=True).tolist()
    # Нормализуем значения корреляции получив итоговые веса
    weights = np.abs(np.array(correlations))
    weights = weights / weights.sum()
    # Рассчитываем взвешенный скор с помощью матричного умножения
    weighted_sum = data[ext_columns].dot(weights)
    return weighted_sum


def count_income_diff_within_groups(data):
    """
    Функция для определения разницы в доходе между средним по группе (пол и образование)
    Args:
        data: Исходный датафрейм.
    Returns:
        difference: Series с разницей в доходе со средним по группе.
    """
    # Группируем по 2 столбцам, находим среднее используя только данные из train (target не Null)
    group_means = (
        data[data['target'].notnull()].groupby(['code_gender', 'name_education_type'])['amt_income_total'].mean()
    )
    # Сопоставляем полученные средние с каждой строки датафрейма
    mean_mapped = data.set_index(['code_gender', 'name_education_type']).index.map(group_means)
    # Считаем разницу между средним, полученным на train
    difference = data['amt_income_total'] - mean_mapped
    return difference


def count_rate(data, db):
    """
    Функция для расчёта процентной ставки на основании предыдущих кредитов клиента
    Args:
        data: Исходный датафрейм.
        db: Объект для подключения к БД
    Returns:
        avg_credit_rate: Series с процентной ставкой полученной на основании предыдущих кредитов клиента.
    """
    # Получаем данные о предыдущих кредитах клиента
    sql_query = """
            SELECT 
                sk_id_curr, name_contract_type, amt_annuity, amt_credit, cnt_payment
            FROM previous_application;
        """
    df_prev = db.fetch_df(sql_query)

    """
    Рассчитываем процентную ставку для предыдущих кредитов
    ((Ежемесячный платеж * кол-во месяцев) - сумма кредита) / сумма кредита -> Находим отношение переплаты к сумме
    Полученное отношение умножаем на (12 месяцев / кол-во месяцев кредита) для получения годовой процентной ставки
    """
    df_prev['credit_rate'] = (((df_prev['amt_annuity'] * df_prev['cnt_payment']) - df_prev['amt_credit'])
                              / df_prev['amt_credit']) * (12 / df_prev['cnt_payment'])
    # Группируем кредиты по id клиента и типу кредита, определяем среднюю процентную ставку внутри групп
    df_prev['avg_credit_rate'] = df_prev.groupby(['sk_id_curr', 'name_contract_type'])['credit_rate'].transform('mean')
    # Группируем строки по 'sk_id_curr', 'name_contract_type' чтобы избавиться от дубликатов
    df_prev_agg = (
        df_prev.groupby(['sk_id_curr', 'name_contract_type'], as_index=False)['avg_credit_rate'].mean()
    )
    # Добавляем среднюю процентную ставку в исходную таблицу
    data = data.merge(df_prev_agg[['sk_id_curr', 'name_contract_type', 'avg_credit_rate']], on=[
        'sk_id_curr', 'name_contract_type'], how='left')
    return data['avg_credit_rate']


def main():
    db = DatabaseClient()
    # Получаем из БД только записи application
    sql_query = """
        SELECT 
            *
        FROM application;
    """
    df = db.fetch_df(sql_query)

    features = pd.DataFrame(index=df['sk_id_curr'])
    features['docs_count'] = count_docs(df).set_axis(df['sk_id_curr'])
    features['flag_full_house_info'] = count_full_house_info(df).set_axis(df['sk_id_curr'])
    features['client_age'] = count_age(df).set_axis(df['sk_id_curr'])
    features['id_age'] = count_id_age(df).set_axis(df['sk_id_curr'])
    get_age_of_id_swap(features)
    get_flag_id_swap_delay(features)
    features['credit_part_of_income'] = count_credit_part_of_income(df).set_axis(df['sk_id_curr'])
    features['avg_child_count_for_adult'] = count_avg_child_count(df).set_axis(df['sk_id_curr'])
    features['income_per_child'] = count_income_per_child(df).set_axis(df['sk_id_curr'])
    features['income_per_adult'] = count_income_per_adult(df).set_axis(df['sk_id_curr'])
    features['weighted_sum'] = count_weighted_sum(df).set_axis(df['sk_id_curr'])
    features['income_diff_from_avg'] = count_income_diff_within_groups(df).set_axis(df['sk_id_curr'])
    features['credit_rate'] = count_rate(df, db).set_axis(df['sk_id_curr'])

    # Сохраняем датафрейм с фичами в csv
    features.to_csv('src/app/modelling/features/application_features.csv', index=True)


main()
