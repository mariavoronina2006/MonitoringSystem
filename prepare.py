import pandas as pd
import numpy as np

pd.set_option('display.max_columns', None)

features = ['vibration', 'motor_current', 'bearing_temp', 'flow', 'pressure']
train_end = '2025-06-30'
vibration_limit = 7.0

def clean(df):
    df = df.copy()

    df = df.drop_duplicates(['pump_id', 'date'])
    df = df[df['status'] == 'work']

    df['pressure'] = df['pressure'].replace(1000, np.nan)
    df.loc[df['vibration'] > vibration_limit, 'vibration'] = np.nan

    df = df.sort_values(['pump_id', 'date'])
    df[features] = df.groupby('pump_id')[features].ffill()
    df[features] = df.groupby('model')[features].transform(lambda x: x.fillna(x.median()))
    return df

def add_features(df):
    df = df.copy().sort_values(['pump_id', 'date'])
    g = df.groupby('pump_id')
    for f in features:
        df[f + '_r7'] = g[f].transform(lambda x: x.rolling(7, min_periods=1).mean())
    df['vib_r7_rel'] = df['vibration_r7'] / df.groupby('model')['vibration'].transform('median')
    df['vib_trend'] = df['vibration_r7'] - g['vibration'].transform(lambda x: x.rolling(30, min_periods=1).mean())
    return df

def main():
    print('\n--- ЗАГРУЗКА ДАННЫХ ---\n')
    df_raw = pd.read_csv('pump_data.csv', parse_dates = ['date'])
    print(df_raw.head())
    print('Размер:', df_raw.shape)

    print('\n--- ПРОВЕРКА КАЧЕСТВА ---\n')

    print('Количество пропусков:\n', df_raw.isna().sum())
    print('Количество дубликатов:', df_raw.duplicated(['pump_id', 'date']).sum())
    print('Заглушек 1000 в pressure:', (df_raw['pressure'] == 1000).sum())
    print('Вибрация выше 7 мм/с:', (df_raw['vibration'] > vibration_limit).sum())
    print('Строк простоя (stop):', (df_raw['status'] == 'stop').sum())

    print('\n--- ОЧИСТКА ---\n')

    df = clean(df_raw)
    print('Размер после очистки:', df.shape)
    print('Пропуски после очистки:\n', df[features].isna().sum())

    df = clean(df_raw)
    df = add_features(df)

    print('\n--- РАЗДЕЛЕНИЕ НА ОБУЧЕНИЕ И ЭКСПЛУАТАЦИЮ ---\n')

    train = df[df['date'] <= train_end]
    exploit = df[df['date'] > train_end]
    print('Обучение:', len(train), 'строк,', train['date'].min().date(), '-', train['date'].max().date())
    print('Эксплуатация:', len(exploit), 'строк,', exploit['date'].min().date(), '-', exploit['date'].max().date())
    print('Доля отказов в обучении:', round(train['failure_7d'].mean() * 100, 2), '%')

    print('\n--- СОХРАНЕНИЕ ---\n')

    train.to_csv('train.csv', index=False)
    exploit.to_csv('exploit.csv', index=False)
    print('Сохранено: train.csv, exploit.csv')


if __name__ == '__main__':
    main()