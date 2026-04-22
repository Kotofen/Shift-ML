import pandas as pd
import pickle
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
from src.app.hw_6.utils import load_train_data


def train_logreg():
    x_train, x_test, y_train, y_test = load_train_data()

    model = LogisticRegression(max_iter=500)
    # Сетка параметров для дальнейшего поиска лучшей комбинации
    param_grid = {
        'C': [0.01, 0.1, 1, 10, 100],  # Степень регуляризации
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear'],  # Указываем solver подходящий и для l1 и для l2
        'class_weight': [None, 'balanced']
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
    with open('models/LogisticRegression.pkl', 'wb') as f:
        pickle.dump(best_model, f)


if __name__ == '__main__':
    train_logreg()
