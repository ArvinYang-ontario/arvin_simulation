import os
import pyodbc, os
from dotenv import load_dotenv

load_dotenv()
class setting:
    def __init__(self):
        pass
    driver = os.getenv('SQL_DRIVER')
    server = os.getenv('SQL_SERVER')
    database = os.getenv('SQL_DATABASE')
    uid = os.getenv('SQL_UID')

    conn = pyodbc.connect('Driver={ODBC Driver 18 for SQL Server};' 
    f'Server=tcp:{server},1433;' 
    f'Database={database};'
    'Authentication=ActiveDirectoryIntegrated;'
    f'UID={uid};'
    'Encrypt=yes;' 'TrustServerCertificate=no;')

    cursor = conn.cursor()





