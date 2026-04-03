import json
from dataclasses import dataclass, asdict
import pandas as pd
from tqdm import tqdm
import gc
import os

# Пути до log файла, и для сохранения полученных csv файлов
log_path = "log/POS_CASH_balance_plus_bureau-001-001.log"
path_to_save_bureau = "log/restored_bureau.csv"
path_to_save_pos_cash = "log/restored_pos_cash_balance.csv"

# Меняем рабочую директорию на 3 уровня выше текущей: project <- src <- app <- utils (log находится в project)
os.chdir("../../..")


# Объект с ID из записей Pos_Cash_Balance
@dataclass
class PosCashBalanceIDs:
    SK_ID_PREV: int
    SK_ID_CURR: int
    NAME_CONTRACT_STATUS: str


# Объект с данными о кредите из записей bureau
@dataclass
class AmtCredit:
    CREDIT_CURRENCY: str
    AMT_CREDIT_MAX_OVERDUE: float
    AMT_CREDIT_SUM: float
    AMT_CREDIT_SUM_DEBT: float
    AMT_CREDIT_SUM_LIMIT: float
    AMT_CREDIT_SUM_OVERDUE: float
    AMT_ANNUITY: float


def unpack_field(dataline, key, transform=None):
    """
    Извлекает и распаковывает вложенный словарь, при необходимости преобразовывает его.
    Args:
        dataline: Исходная строка с данными.
        key: Ключ преобразовываемого поля словаря.
        transform: Функция для преобразования значения.
    """
    value = dataline.pop(key)
    if transform:
        value = transform(value)
    dataline.update(value)


def process_bureau_dataline(dataline):
    """
    Обрабатывает строку с данными из таблицы bureau из лога, приводя её к нужному виду.
    Args:
        dataline: Строка с данными из таблицы bureau из лога.
    Returns:
        dict: Словарь с данными из таблицы bureau, соответствующий строке таблицы.
    """
    # Раскрываем вложенный словарь
    unpack_field(dataline, 'record')
    # Преобразуем объект с данными в словарь, после чего раскрываем его
    unpack_field(
        dataline,
        'AmtCredit',
        transform=lambda x: asdict(eval(x))
    )
    return dataline


def process_pos_cash_dataline(dataline) -> dict:
    """
    Обрабатывает строку с данными из таблицы pos_cash_balance из лога,
    приводя её к нужному виду.
    Args:
        dataline: Строка с данными из таблицы pos_cash_balance из лога.
    Returns:
        dict: Словарь с данными из таблицы pos_cash_balance, соответствующий строке таблицы.
    """
    # Преобразуем объект с данными в словарь, после чего раскрываем его
    unpack_field(
        dataline,
        'PosCashBalanceIDs',
        transform=lambda x: asdict(eval(x))
    )
    return dataline


def read_log_file(path_to_log):
    """
    Функция для чтения log файла
    Args:
        path_to_log: Путь до log файла.
    Returns:
        list: Список строк из таблицы bureau, полученный из log файла.
        list: Список строк из таблицы pos_cash_balance, полученный из log файла.
    """
    bureau_data = []
    pos_cash_data = []

    try:
        with open(path_to_log) as f:
            for line in tqdm(f):
                # Обработчик ошибки чтения JSON
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"JSON error: {e}, line: {line[:100]}")
                    continue

                # Определяем к какой таблице относится строка и выполняем её преобразование
                match data['type']:
                    case 'bureau':
                        # Обработчик ошибки преобразования строки bureau
                        try:
                            bureau_data.append(process_bureau_dataline(data['data']))
                        except Exception as e:
                            print(f"Ошибка преобразования bureau: {e}, data: {data}")
                    case 'POS_CASH_balance':
                        for rec in data['data']['records']:
                            # Обработчик ошибки преобразования строки pos_cash_balance
                            try:
                                pos_cash_data.append({
                                    'CNT_INSTALMENT': data['data']['CNT_INSTALMENT'],
                                    **process_pos_cash_dataline(rec)})
                            except Exception as e:
                                print(f"Ошибка преобразования pos_cash_balance: {e}, data: {data}")
                    case _:
                        print('Error matching row type for: ', data)

        return bureau_data, pos_cash_data
    except FileNotFoundError:
        # Обработчик ошибки чтения log файла
        print(f"log файл не обнаружен: {path_to_log}")
        return [], []


def main(path_bureau, path_pos):
    bureau_data, pos_cash_balance_data = read_log_file(log_path)

    bureau_df = pd.DataFrame(bureau_data)
    # Удаляем из памяти массив со строками bureau, чтобы освободить оперативную память
    del bureau_data
    gc.collect()

    bureau_df.to_csv(path_bureau, index=False)
    # После сохранения в csv, удаляем из памяти датафрейм bureau, чтобы освободить оперативную память
    del bureau_df
    gc.collect()

    pos_cash_balance_df = pd.DataFrame(pos_cash_balance_data)
    # Удаляем из памяти массив со строками bureau, чтобы освободить оперативную память
    del pos_cash_balance_data
    gc.collect()

    pos_cash_balance_df.to_csv(path_pos, index=False)


main(path_to_save_bureau, path_to_save_pos_cash)
