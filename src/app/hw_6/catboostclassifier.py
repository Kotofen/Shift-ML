import pandas as pd
import os
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
from src.app.hw_6.utils import load_train_data


def train_catboost():
    x_train, x_test, y_train, y_test = load_train_data(catboost=True)

    model = CatBoostClassifier(verbose=100, random_state=13)
    # Сетка параметров для дальнейшего поиска лучшей комбинации
    param_grid = {
        'iterations': [500],
        'learning_rate': [0.05, 0.1],
        'depth': [6, 8],
        'l2_leaf_reg': [3, 5]
    }
    # Кросс-валидация
    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=3,
        scoring='roc_auc',
        n_jobs=-1
    )

    grid.fit(
        x_train,
        y_train,
        cat_features=['code_gender']
    )

    print("Лучшие параметры:", grid.best_params_)
    print("Лучший ROC-AUC (CV):", grid.best_score_)

    best_model = grid.best_estimator_
    y_proba = best_model.predict_proba(x_test)[:, 1]
    print("Test ROC-AUC:", roc_auc_score(y_test, y_proba))

    # Create the directory if it doesn't exist
    if not os.path.exists('models'):
        os.makedirs('models')
    best_model.save_model('.models/CatBoostClassifier.pkl')


if __name__ == '__main__':
    train_catboost()
