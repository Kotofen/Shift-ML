import os

db_user = os.environ["DB_USER"]
db_password = os.environ["DB_PASSWORD"]
db_name = 'home_credit'

data_path = "C:/Users/ivka2/PycharmProjects/Shift-ML/home-credit-default-risk"

DB_ARGS = {
    'database': db_name,
    'host': '127.0.0.1',
    'user': db_user,
    'password': db_password,
    'port': 5432,
}
