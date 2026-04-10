import pandas as pd
import pickle
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score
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
            amt_income_total,
            amt_annuity,
            amt_credit,
            code_gender,
            cnt_children,
            FLOOR((DAYS_BIRTH * -1)/365.25) as age,
            region_rating_client,
            target
        FROM application
        WHERE target is not null;
    """

    df = db.fetch_df(sql_query)
    return df


def remove_nulls(data):
    """
    Убирает пропуски из столбца amt_annuity
    Returns:
        DataFrame: Датафрейм без пропусков данных.
    """
    # Пропущенные значения присутствуют только в столбце amt_annuity
    # Так как пропущено всего 12 значений из 300 тысяч, целесообразно будет удалить строки с Null
    data = data.dropna()
    return data


def gender_code(data):
    """
    Кодирует категориальный столбец code_gender с помощью Label Encoder.
    Returns:
        DataFrame: Датафрейм с закодированным категориальным признаком.
    """
    le = LabelEncoder()
    data['code_gender'] = le.fit_transform(data['code_gender'])
    return data


def scale_x(train, test):
    """
    Нормирует все значения числовых признаков.
    Returns:
        DataFrame: Датафрейм с нормированными числовыми признаками.
    """
    scaler = StandardScaler()
    numeric_features = ['amt_income_total', 'amt_annuity', 'amt_credit', 'cnt_children', 'age', 'region_rating_client']
    # Определение диапазонов для масштабирования данных происходит на обучающей выборке
    train[numeric_features] = scaler.fit_transform(train[numeric_features])
    test[numeric_features] = scaler.transform(test[numeric_features])
    return train, test


def main():
    # Загружаем данные
    df = load_data()
    # Убираем пропущенные значения
    df = remove_nulls(df)
    # Кодируем столбец со строковыми данными (code_gender)
    df = gender_code(df)

    y = df['target']
    x = df.drop(columns=['target'])

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=True, random_state=13)
    # Нормируем числовые признаки
    x_train, x_test = scale_x(x_train, x_test)

    model = DecisionTreeClassifier(random_state=13)
    # Сетка параметров для дальнейшего поиска лучшей комбинации
    param_grid = {
        'max_depth': [3, 5, 7, 10, None],  # Максимальная глубина дерева
        'min_samples_split': [2, 10, 50, 100],  # Минимальное кол-во экземпляров для разбиения
        'min_samples_leaf': [1, 5, 10, 20],  # Минимальное кол-во объектов в листе
        'max_features': [None, 'sqrt', 'log2']  # На сколько признаков смотреть при разбиение
    }
    # Кросс-валидация
    grid = GridSearchCV(
        model,
        param_grid,
        scoring='roc_auc',  # ROC-AUC в качестве оценочной метрики для определения наилучшей модели
        n_jobs=-1  # Используем все ядра для ускорения рассчёта
    )
    grid.fit(x_train, y_train)

    print("Лучшие параметры:", grid.best_params_)
    print("Лучший ROC-AUC (CV):", grid.best_score_)

    best_model = grid.best_estimator_
    y_proba = best_model.predict_proba(x_test)[:, 1]
    print("Test ROC-AUC:", roc_auc_score(y_test, y_proba))

    with open('TreeClassifier.pkl', 'wb') as f:
        pickle.dump(best_model, f)


main()
