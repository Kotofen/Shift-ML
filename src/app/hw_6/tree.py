import pandas as pd
import pickle
import os
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
from src.app.hw_6.utils import load_train_data


def train_tree():
    x_train, x_test, y_train, y_test = load_train_data()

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
    train_tree()
