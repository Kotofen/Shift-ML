import pickle
import os
from sklearn.model_selection import train_test_split
from src.app.hw_6.utils import load_data, remove_nulls, gender_code_ohe, scale_x


def data_preprocess():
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

    # Масштабируем числовые признаки
    x_train, x_test = scale_x(x_train, x_test)

    # Create the directory if it doesn't exist
    if not os.path.exists('data'):
        os.makedirs('data')
    # Сохраняем данные для обучения CatBoost (без кодирования категорий)
    with open('data/CatBoostData.pkl', 'wb') as f:
        pickle.dump((x_train, x_test, y_train, y_test), f)

    # Кодируем столбец со строковыми данными (code_gender)
    x_train, x_test = gender_code_ohe(x_train, x_test)

    # Сохраняем данные для обучения остальных моделей (с кодированием категорий)
    with open('data/Data.pkl', 'wb') as f:
        pickle.dump((x_train, x_test, y_train, y_test), f)


if __name__ == '__main__':
    data_preprocess()
