import pandas as pd
import pickle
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


def gender_code_ohe(train, test):
    """
    Кодирует категориальный столбец code_gender с помощью One Hot Encoder.
    Args:
        train: Тренировочная выборка.
        test: Тестовая выборка
    Returns:
        train, test (DataFrame): Тренировочная и тестовая выборки с закодированным категориальным признаком.
    """
    ohe = OneHotEncoder()
    train_gender = train[['code_gender']]
    test_gender = test[['code_gender']]
    train_codes = ohe.fit_transform(train_gender).toarray()
    test_codes = ohe.transform(test_gender).toarray()
    feature_names = ohe.get_feature_names_out()
    train = pd.concat(
        [
            train.select_dtypes(exclude='object').reset_index(drop=True),
            pd.DataFrame(train_codes, columns=feature_names).astype(int)
        ], axis=1)
    test = pd.concat(
        [
            test.select_dtypes(exclude='object').reset_index(drop=True),
            pd.DataFrame(test_codes, columns=feature_names).astype(int)
        ], axis=1)
    return train, test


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


def load_train_data(path_to_files='data/', catboost=False):
    """
    Загрузка подготовленных данных для обучения моделей.
    Args:
        catboost (bool): Default to False. Если True, загружает данные без кодирования категориальных признаков.
        path_to_files (str): Путь до директории с файлами
    Returns:
        x_train, x_test, y_train, y_test (DataFrame): Тренировочная и тестовая выборки для обучения моделей.
    """
    if catboost:
        with open(path_to_files + 'CatBoostData.pkl', 'rb') as f:
            x_train, x_test, y_train, y_test = pickle.load(f)
        return x_train, x_test, y_train, y_test

    with open(path_to_files + 'Data.pkl', 'rb') as f:
        x_train, x_test, y_train, y_test = pickle.load(f)
    return x_train, x_test, y_train, y_test
