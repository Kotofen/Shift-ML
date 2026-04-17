import pandas as pd
import pickle
import os
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import roc_auc_score
from src.app.hw_6.utils import load_data, remove_nulls, gender_code_ohe, scale_x


def main():
    # Загружаем данные
    df = load_data()
    # Убираем пропущенные значения
    df = remove_nulls(df)

    # Переводим bool в int
    df['flag_own_car'] = df['flag_own_car'].astype(int)
    df['flag_own_realty'] = df['flag_own_realty'].astype(int)

    y = df['target']
    x = df.drop(columns=['target'])

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=True, random_state=13)

    # Кодируем столбец со строковыми данными (code_gender)
    x_train, x_test = gender_code_ohe(x_train, x_test)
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

    # Create the directory if it doesn't exist
    if not os.path.exists('models'):
        os.makedirs('models')
    with open('models/TreeClassifier.pkl', 'wb') as f:
        pickle.dump(best_model, f)


if __name__ == '__main__':
    main()
