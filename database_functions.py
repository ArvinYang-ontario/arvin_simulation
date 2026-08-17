import pandas as pd
from config import setting
from dotenv import load_dotenv


load_dotenv()

setting = setting() #CONFIGURATION, CONNECTING TO DATABASE
cursor = setting.cursor

class Functions:

    def exec(self, table:str):
        cursor.execute(table)
        data =[]
        columns = [col[0] for col in cursor.description]
        # data.append(columns) # remove if dataframe
        for row in cursor.fetchall():
            data.append(list(row))

        return pd.DataFrame(data, columns=columns)
    def safe_to_numeric(self, col):
        '''
         need to go with apply(safe_to_numeric, axis=0)
         that goes col by col and do the conversion

        :param self: class
        :param col: colimn
        '''
        try:
            return pd.to_numeric(col)
        except ValueError:
            return col
