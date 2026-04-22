from src.app.hw_6.data_preprocess import data_preprocess
from src.app.hw_6.logreg import train_logreg
from src.app.hw_6.tree import train_tree
from src.app.hw_6.forest import train_forest
from src.app.hw_6.catboostclassifier import train_catboost


def main():
    # Подготавливаем данные для обучения
    data_preprocess()
    # Обучаем модель логистической регрессии
    train_logreg()
    # Обучаем модель дерева
    train_tree()
    # Обучаем модель случайного леса
    train_forest()
    # Обучаем модель catboost
    train_catboost()


if __name__ == "__main__":
    main()
