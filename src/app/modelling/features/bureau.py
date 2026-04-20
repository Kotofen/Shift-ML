import pandas as pd
import numpy as np
from src.app.utils.db_work import DatabaseClient


def count_max_overdue(data):
    """
    Функция для определения максимальной просрочки по кредиту у клиента
    Args:
        data: Исходный датафрейм.
    Returns:
        max_overdue: Series с максимальной просрочкой по кредиту у клиента.
    """
    max_overdue = data.groupby('sk_id_curr')['amt_credit_sum_overdue'].max()
    return max_overdue


def count_min_overdue(data):
    """
    Функция для определения минимальной просрочки по кредиту у клиента
    Args:
        data: Исходный датафрейм.
    Returns:
        min_overdue: Series с минимальной просрочкой по кредиту у клиента.
    """
    min_overdue = data.groupby('sk_id_curr')['amt_credit_sum_overdue'].min()
    return min_overdue


def count_overdue_ratio(data):
    """
    Функция для определения отношения просроченной суммы к общей сумме кредита у клиента
    Args:
        data: Исходный датафрейм.
    Returns:
        ratio: Series с отношением просроченной суммы к общей сумме кредита у клиента.
    """
    # Делим общую сумму активных кредитов на общую сумму их просрочки
    active_data = data[data['credit_active'] == 'Active']
    ratio = (
            active_data.groupby('sk_id_curr')['amt_credit_sum_overdue'].sum() /
            active_data.groupby('sk_id_curr')['amt_credit_sum'].sum()
    )
    # При выделении активных кредитов могла потеряться часть клиентов, добавим их обратно со значениями 0
    all_clients = sorted(data['sk_id_curr'].unique())
    ratio = ratio.reindex(all_clients, fill_value=0)
    return ratio


def count_credit_type_counts(data, features):
    """
    Функция для подсчёта кол-ва кредитов каждого типа у клиента
    Args:
        data: Исходный датафрейм.
        features: Dataframe в который добавляется информация
    Returns:
        features: Dataframe в который добавляется информация о кол-ве кредитов.
    """
    # Находим для каждого клиента кол-во кредитов каждого типа
    counts = data.groupby('sk_id_curr')['credit_type'].value_counts().unstack(fill_value=0)
    # Добавим к названию столбцов в конце единый суффикс
    counts = counts.add_suffix('_count')
    # Объединяем датафрейм с фичами и полученные столбцы
    features = features.merge(counts, on='sk_id_curr', how='left')
    return features


def count_overdue_counts_by_type(data, features):
    """
    Функция для подсчёта кол-ва кредитов каждого типа с просрочками у клиента
    Args:
        data: Исходный датафрейм.
        features: Dataframe в который добавляется информация
    Returns:
        features: Dataframe в который добавляется информация о кол-ве кредитов.
    """
    # Находим для каждого клиента кол-во кредитов каждого типа, по которым были просрочки
    counts = data[data['amt_credit_sum_overdue'] > 0].groupby(
        'sk_id_curr')['credit_type'].value_counts().unstack(fill_value=0)
    # Добавим к названиям столбцов в конце единый суффикс
    counts = counts.add_suffix('_count_overdue')
    # Объединяем датафрейм с фичами и полученные столбцы
    features = features.merge(counts, on='sk_id_curr', how='left')
    # Для всех sk_id_curr у которых нет просрочек заполняем столбцы нулями
    features[counts.columns.tolist()] = features[counts.columns.tolist()].fillna(0)
    return features


def count_closed_counts_by_type(data, features):
    """
    Функция для подсчёта кол-ва закрытых кредитов каждого типа у клиента
    Args:
        data: Исходный датафрейм.
        features: Dataframe в который добавляется информация
    Returns:
        features: Dataframe в который добавляется информация о кол-ве кредитов.
    """
    # Находим для каждого клиента кол-во закрытых кредитов каждого типа
    counts = data[data['credit_active'] == 'Closed'].groupby(
        'sk_id_curr')['credit_type'].value_counts().unstack(fill_value=0)
    # Добавим к названиям столбцов в конце единый суффикс
    counts = counts.add_suffix('_count_closed')
    # Объединяем датафрейм с фичами и полученные столбцы
    features = features.merge(counts, on='sk_id_curr', how='left')
    # Для всех sk_id_curr у которых нет закрытых кредитов заполняем столбцы нулями
    features[counts.columns.tolist()] = features[counts.columns.tolist()].fillna(0)
    return features


def main():
    # Загружаем данные таблицы из БД
    db = DatabaseClient()
    sql_query = """
            SELECT 
                *
            FROM bureau;
        """
    df = db.fetch_df(sql_query)

    # Добавляем фичи в датафрейм
    features = count_max_overdue(df).to_frame(name='max_overdue')
    features['min_overdue'] = count_min_overdue(df)
    features['overdue_ratio'] = count_overdue_ratio(df)
    features = count_credit_type_counts(df, features)
    features = count_overdue_counts_by_type(df, features)
    features = count_closed_counts_by_type(df, features)

    # Сохраняем датафрейм с фичами в csv
    features.to_csv('src/app/modelling/features/bureau_features.csv', index=True)


main()
