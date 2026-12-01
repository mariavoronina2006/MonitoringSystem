import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

pd.set_option('display.max_columns', None)

features = ['vibration', 'motor_current', 'bearing_temp', 'flow', 'pressure']
train_end = '2025-06-30'
vibration_limit = 7.0

print('\n--- ЗАГРУЗКА ДАННЫХ ---\n')

df_raw = pd.read_csv('pump_data.csv', parse_dates=['date'])
print(df_raw.head())
print('Размер:', df_raw.shape)

print('\n--- ПРОВЕРКА КАЧЕСТВА ---\n')

print('Количество пропусков:\n', df_raw.isna().sum())
print('Количество дубликатов:', df_raw.duplicated(['pump_id', 'date']).sum())
print('Заглушек 1000 в pressure:', (df_raw['pressure'] == 1000).sum())
print('Вибрация выше 7 мм/с:', (df_raw['vibration'] > vibration_limit).sum())
print('Строк простоя (stop):', (df_raw['status'] == 'stop').sum())

print('\n--- ОЧИСТКА ---\n')

df = df_raw.copy()

df = df.drop_duplicates(['pump_id', 'date'])
df = df[df['status'] == 'work']

df['pressure'] = df['pressure'].replace(1000, np.nan)
df.loc[df['vibration'] > vibration_limit, 'vibration'] = np.nan

df = df.sort_values(['pump_id', 'date'])
df[features] = df.groupby('pump_id')[features].ffill()
df[features] = df.groupby('model')[features].transform(lambda x: x.fillna(x.median()))

print('Размер после очистки:', df.shape)
print('Пропуски после очистки:\n', df[features].isna().sum())