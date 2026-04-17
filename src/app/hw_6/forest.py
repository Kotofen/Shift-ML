import pandas as pd
import pickle
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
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

    model = RandomForestClassifier(random_state=13)
    # Сетка параметров для дальнейшего поиска лучшей комбинации
    param_grid = {
        'n_estimators': [50, 100, 200],  # Кол-во деревьев
        'max_depth': [5, 7, 10],  # Максимальная глубина дерева
        'min_samples_split': [10, 50],  # Минимальное кол-во экземпляров для разбиения
        'min_samples_leaf': [5, 10],  # Минимальное кол-во объектов в листе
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
    with open('models/ForestClassifier.pkl', 'wb') as f:
        pickle.dump(best_model, f)


if __name__ == '__main__':
    main()
