import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from src.app.utils.db_work import DatabaseClient


def load_data():
    """
    Загружает данные для обучения модели из базы данных
    Returns:
        DataFrame: Датафрейм с данными, полученными из БД.
    """
    db = DatabaseClient()
    sql_query = """
        SELECT
            amt_income_total, amt_annuity, amt_credit,
            code_gender, cnt_children,
            FLOOR((DAYS_BIRTH * -1)/365.25) as age,
            FLOOR((DAYS_EMPLOYED * -1)/365.25) as work_exp,
            region_rating_client,
            flag_own_car, flag_own_realty,
            ext_source_1, ext_source_2, ext_source_3,
            target
        FROM application
        WHERE target is not null;
    """

    df = db.fetch_df(sql_query)
    return df


def remove_nulls(data):
    """
    Убирает пропуски из столбца amt_annuity
    Args:
        data: Преобразовываемый датафрейм.
    Returns:
        DataFrame: Датафрейм без пропусков данных.
    """
    # Пропущенные значения присутствуют только в столбце amt_annuity
    # Так как пропущено всего 12 значений из 300 тысяч, целесообразно будет удалить строки с Null
    data[['ext_source_1', 'ext_source_2', 'ext_source_3']] = data[['ext_source_1', 'ext_source_2', 'ext_source_3']].fillna(0)
    data = data.dropna()
    # В столбце work_exp (рабочий стаж) вместо пропущенных значений присутствует -1000 для неработающих клиентов
    # Заменим эти значения на 0
    data.loc[data['work_exp'] == -1000, 'work_exp'] = 0
    return data


def gender_code_ohe(data):
    """
    Кодирует категориальный столбец code_gender с помощью One Hot Encoder.
    Args:
        data: Преобразовываемый датафрейм.
    Returns:
        DataFrame: Датафрейм с закодированным категориальным признаком.
    """
    ohe = OneHotEncoder()
    data_gender = data[['code_gender']]
    codes = ohe.fit_transform(data_gender).toarray()
    feature_names = ohe.get_feature_names_out()
    data = pd.concat(
        [
            data.select_dtypes(exclude='object').reset_index(drop=True),
            pd.DataFrame(codes, columns=feature_names).astype(int)
        ], axis=1)
    return data


def le_gender_code(data):
    """
    Кодирует категориальный столбец code_gender с помощью Label Encoder.
    Args:
        data: Преобразовываемый датафрейм.
    Returns:
        DataFrame: Датафрейм с закодированным категориальным признаком.
    """
    le = LabelEncoder()
    data['code_gender'] = le.fit_transform(data['code_gender'])
    return data


def scale_x(train, test):
    """
    Нормирует все значения числовых признаков.
    Args:
        train: Обучающая выборка.
        test: Преобразовываемый датафрейм.
    Returns:
        DataFrame: Датафрейм с нормированными числовыми признаками.
    """
    scaler = StandardScaler()
    numeric_features = ['amt_income_total', 'amt_annuity', 'amt_credit',
                        'cnt_children', 'age', 'region_rating_client', 'work_exp']
    # Определение диапазонов для масштабирования данных происходит на обучающей выборке
    train[numeric_features] = scaler.fit_transform(train[numeric_features])
    test[numeric_features] = scaler.transform(test[numeric_features])
    return train, test
