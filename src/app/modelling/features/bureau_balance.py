import pandas as pd
import numpy as np
from src.app.utils.db_work import DatabaseClient


def count_active_closed_credits(data):
    """
    Функция для подсчёта кол-ва закрытых и активных кредитов
    Args:
        data: Исходный датафрейм.
    Returns:
        features: Dataframe в который добавлена информация о кол-ве кредитов.
    """
    # Закрытые кредиты имеют статус C
    closed = data[data['status'] == 'C'].groupby('sk_id_curr').size()
    # Активные кредиты имеют статусы от 0 до 5 в зависимости от срока просрочки
    active = data[data['status'].isin(['0', '1', '2', '3', '4', '5'])].groupby('sk_id_curr').size()
    # Добавляем все sk_id_curr по которым нет данных заполняя их значения 0
    all_clients = sorted(data['sk_id_curr'].unique())
    closed = closed.reindex(all_clients, fill_value=0)
    active = active.reindex(all_clients, fill_value=0)
    return pd.concat([active, closed], axis=1, keys=['active_credits', 'closed_credits'])


def count_diff_dpd_overdue(data, features):
    """
    Функция для подсчёта кол-ва кредитов по разным дням просрочки
    Args:
        data: Исходный датафрейм.
        features: Dataframe в который добавляется информация
    Returns:
        features: Dataframe в который добавлена информация о кол-ве кредитов.
    """
    # Считаем кол-во кредитов с разными днями просрочки для каждого клиента и добавляем префикс к названиям столбцов
    dpd_counts = data[data['status'].isin([
        '1', '2', '3', '4', '5'])].groupby('sk_id_curr')['status'].value_counts().unstack(fill_value=0)
    dpd_counts = dpd_counts.add_prefix('dpd_overdue_')
    # Добавляем клиентов без просрочек со значениями 0
    all_clients = sorted(data['sk_id_curr'].unique())
    dpd_counts = dpd_counts.reindex(all_clients, fill_value=0)
    # Добавляем полученные кол-ва в датафрейм с фичами
    features = features.merge(dpd_counts, on='sk_id_curr', how='left')
    return features


def count_credits_count(data):
    """
    Функция для подсчёта общего кол-ва кредитов для клиентов
    Args:
        data: Исходный датафрейм.
    Returns:
        credit_count: Series с общим кол-вом кредитов по каждому клиенту
    """
    credit_count = data.groupby('sk_id_curr')['sk_id_curr'].size()
    return credit_count


def count_credit_ratios(features):
    """
    Функция для расчёта отношений просроченных, активных и закрытых кредитов к общему числу
    Args:
        features: Датафрейм с рассчитанными ранее кол-вами кредитов каждого типа, и общего кол-ва.
    """
    features['active_ratio'] = features['active_credits'].div(features['credit_count'], fill_value=np.nan)
    features['closed_ratio'] = features['closed_credits'].div(features['credit_count'], fill_value=np.nan)
    features['dpd_overdue_1_ratio'] = features['dpd_overdue_1'].div(features['credit_count'], fill_value=np.nan)
    features['dpd_overdue_2_ratio'] = features['dpd_overdue_2'].div(features['credit_count'], fill_value=np.nan)
    features['dpd_overdue_3_ratio'] = features['dpd_overdue_3'].div(features['credit_count'], fill_value=np.nan)
    features['dpd_overdue_4_ratio'] = features['dpd_overdue_4'].div(features['credit_count'], fill_value=np.nan)
    features['dpd_overdue_5_ratio'] = features['dpd_overdue_5'].div(features['credit_count'], fill_value=np.nan)


def get_gap_between_last_closed_credit(data):
    """
    Функция для подсчёта интервала между текущим и последним закрытым кредитами
    Args:
        data: Исходный датафрейм.
    Returns:
        gap: Series с интервалами в днях
    """
    """
    Рассматриваем только однозначно закрытые кредиты (статус C). Часть данных может быть потеряна, т.к. могут быть 
    закрытые кредиты с последним статусом X (нет данных), но этим статусом могут обладать и активные займы
    Т.к. в months_balance числа отрицательные, берём максимальное чтобы найти самый недавний закрытый кредит
    """
    gap = -(data[data['status'] == 'C'].groupby('sk_id_curr')['months_balance'].max())
    all_clients = sorted(data['sk_id_curr'].unique())
    gap = gap.reindex(all_clients, fill_value=0)
    return gap


def get_days_since_last_active_credit(data):
    """
    Функция для подсчёта интервала между текущим и последним активным кредитом
    Args:
        data: Исходный датафрейм.
    Returns:
        gap: Series с интервалами в днях
    """
    active_statuses = ['0', '1', '2', '3', '4', '5']  # Активные кредиты имеют статус 0-5
    # Т.к. у нас оставлены только наиболее актуальные записи по кредитам, то мы ищем наиболее свежую активную запись
    gap = -(data[data['status'].isin(active_statuses)].groupby('sk_id_curr')['months_balance'].max())
    all_clients = sorted(data['sk_id_curr'].unique())
    gap = gap.reindex(all_clients, fill_value=0)
    return gap


def main():
    db = DatabaseClient()

    # Загружаем таблицу bureau_balance из БД. Получаем не все записи, а только самую актуальную по каждому кредиту
    sql_query = """
            SELECT DISTINCT ON (bb.sk_bureau_id) *
            FROM bureau_balance bb
            ORDER BY 
                bb.sk_bureau_id, 
                bb.months_balance DESC;
        """
    df_bb = db.fetch_df(sql_query)

    # Загружаем таблицу bureau для объединения с bureau_balance
    sql_query = """
                SELECT 
                    *
                FROM bureau;
            """
    df_b = db.fetch_df(sql_query)

    # Соединяем bureau_balance и bureau, оставляя только те строки, данные по которым есть в обоих таблицах
    merged_df = df_b.merge(df_bb, left_on='sk_id_bureau', right_on='sk_bureau_id', how='inner')
    # Добавляем фичи в датафрейм
    features = count_active_closed_credits(merged_df)
    features = count_diff_dpd_overdue(merged_df, features)
    features['credit_count'] = count_credits_count(merged_df)
    count_credit_ratios(features)
    features['days_since_last_closed_credit'] = get_gap_between_last_closed_credit(merged_df)
    features['days_since_last_active_credit'] = get_days_since_last_active_credit(merged_df)

    # Сохраняем датафрейм с фичами в csv
    features.to_csv('src/app/modelling/features/bureau_balance_features.csv', index=True)


main()
