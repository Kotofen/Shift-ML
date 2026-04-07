import psycopg2
import pandas as pd
from datetime import datetime
from src.config.db_config import DB_ARGS


def calc_duration(func):
    def wrapper(self, *args, **kwargs):
        time_before = datetime.now()
        result = func(self, *args, **kwargs)
        time_after = datetime.now()
        time_delta = time_after - time_before
        print(f"Время выполнения: {str(time_delta).split('.')[0]}")
        return result

    return wrapper


class DatabaseClient:
    def __init__(self, db_args: dict = DB_ARGS):
        self.db_args = db_args

    def _connect(self):
        return psycopg2.connect(**self.db_args)

    @calc_duration
    def execute_query(self, query: str):
        """
        Выполняет SQL-запрос без возврата результата (INSERT, UPDATE и т.д.)
        """
        conn = self._connect()
        try:
            cursor = conn.cursor()
            cursor.execute(query)
            conn.commit()
        except (Exception, psycopg2.Error) as error:
            print("Error while executing query:", error)
        finally:
            cursor.close()
            conn.close()

    @calc_duration
    def fetch_df(self, query: str) -> pd.DataFrame:
        """
        Выполняет SQL-запрос и возвращает DataFrame
        """
        conn = self._connect()
        try:
            df = pd.read_sql(query, conn)
            return df
        except (Exception, psycopg2.Error) as error:
            print("Error while executing query:", error)
        finally:
            conn.close()
