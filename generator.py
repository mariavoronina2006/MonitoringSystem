import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

print('--- АНАЛИЗ ЭТАЛОННОГО НАБОРА ДАННЫХ ---')
ref = pd.read_csv('sensor.csv', index_col = 0, parse_dates=['timestamp'])
print(ref.head(10), '\n')

print(ref['machine_status'].value_counts())
print('размер ', ref.shape)
print('период ', ref['timestamp'].min(), '-', ref['timestamp'].max())
print('шаг изменений ', ref['timestamp'].diff().mode()[0], '\n')

sensors = {
    'sensor_00': 'vibration',
    'sensor_05': 'motor_current',
    'sensor_44': 'bearing_temp',
    'sensor_35': 'flow',
    'sensor_51': 'pressure'
}

features = list(sensors.values())
ref = ref[['timestamp', 'machine_status'] + list(sensors)].rename(columns=sensors)
print(ref.head())
ref[features] = ref[features].replace(1000, np.nan) #заглушки 
normal = ref[ref['machine_status'] == 'NORMAL']
daily = normal.set_index('timestamp')[features].resample('D').mean().dropna()
print(daily.describe().T.round(2))
print(daily.head(8))


print('\nРазброс значений: коэффициент вариации')
cv = (daily.std() / daily.mean()).round(3)
print(cv)

print('\nКорреляция между признаками')
corr = daily.corr()
print(corr)
plt.figure(figsize=(6,5))
sns.heatmap(corr, annot = True, fmt = '.2f', cmap='coolwarm', vmin = -1, vmax = 1)
plt.title('Корреляция в эталонном датасете')
plt.show()

print('\nПропуски и заглушки')
raw = pd.read_csv('sensor.csv', usecols=list(sensors)).rename(columns=sensors)
print(raw.head(), '\n')
missing = raw.isna().mean().round(4)
sentinel = (raw == 1000).mean().round(4)
print(pd.DataFrame({'missing': missing, 'sentinel_1000': sentinel}))

print('\nИзменение показателей перед отказом')
failures_ref = ref.loc[ref['machine_status'] == 'BROKEN', 'timestamp']
base = normal[features].median()
rows = []
for i in failures_ref:
    w = normal[(normal['timestamp'] >= i - pd.Timedelta(days = 7)) & 
               (normal['timestamp'] < i)]
    if len(w) > 0:
        rows.append(w[features].mean() / base)
pre_failure = pd.DataFrame(rows).median().round(3)
print(pre_failure)

print('\nЧастота отказов и простои')
days_ref = (ref['timestamp'].max() - ref['timestamp'].min()).days
failures_per_year = len(failures_ref) / days_ref * 365
block = ref['machine_status'].ne(ref['machine_status'].shift()).cumsum()
runs = ref.groupby(block).agg(status=('machine_status', 'first'), minutes=('timestamp', 'size'))
downtime = runs.loc[runs['status'] == 'RECOVERING', 'minutes'] / 60 / 24
print('Отказов в год: ', round(failures_per_year))
print('Медина простоя, сут: ', round(downtime.median(), 2))
print('Максимум простоя, сут: ', round(downtime.max(), 2))

print('\n--- ПАРАМЕТРЫ ГЕНЕРИРУЕМОГО НАБОРА ---\n')
rng = np.random.default_rng(7)
n_pumps = 100
start = pd.Timestamp('2025-01-01')
dates = pd.date_range(start, periods = 730, freq='D')
train_end = pd.Timestamp('2025-06-30')
horizon = 7

base_values = {
    'A': {'vibration' : 2.5, 'motor_current': 85, 'bearing_temp': 55, 'flow': 105, 'pressure': 9.5},
    'B': {'vibration' : 3.0, 'motor_current': 116, 'bearing_temp': 58, 'flow': 105, 'pressure': 14.2},
    'C': {'vibration' : 1.8, 'motor_current': 80, 'bearing_temp': 52, 'flow': 110, 'pressure': 9.8},
}

wear_effect = (pre_failure - 1).to_dict()
wear_effect['vibration'] = 0.4

noise_cv = cv.to_dict()
missing_share = {f: max(missing[f], 0.003) for f in features}
sentinel_share = sentinel['pressure']
outlier_share = 0.005
duplicate_share = 0.003

print(pd.DataFrame({'base_A': base_values['A'], 'noise_cv': noise_cv, 'wear_effect': wear_effect, 'missing': missing_share}).round(3))

print('\nСценарии дрейфа')
drift_log = pd.DataFrame([
    {'type': 'повторяющийся', 'start': '2025-01-01', 'end': '2026-12-31', 'description': 'сезонные колебания температуры воздуха и температуры подшипников'},
    {'type': 'внезапный', 'start': '2025-10-01', 'end': '2025-10-01', 'description': 'замена датчиков вибрации на 30% насосов со смещением калибровки + 0.8 мм/с'},
    {'type': 'постепенный', 'start': '2026-01-01', 'end': '2026-06-30', 'description': 'поэтапная замена насосов модели А насосами новой модели С'},
    {'type': 'инкрементальный', 'start': '2026-03-01', 'end': '2026-08-31', 'description': 'плавный рост нагрузки на 15%, при тех же показаниях риск отказа растет'}
])

sensor_replaced = rng.choice(n_pumps, size = int(n_pumps * 0.3), replace = False)
sensor_date = pd.Timestamp('2025-10-01')
load_start, load_end = pd.Timestamp('2026-03-01'), pd.Timestamp('2026-08-31')
print(drift_log)

print('\nОписание насосов')
pumps = pd.DataFrame({
    'pump_id': [f'P{i:03d}' for i in range(1, n_pumps + 1)],
    'model': rng.choice(['A', 'B'], size = n_pumps, p = [0.6, 0.4]),
    'age_years': rng.integers(1, 16, size = n_pumps), 
    'wear_rate': rng.lognormal(np.log(1 / 160), 0.35, size = n_pumps),
    'maint_period': rng.integers(150, 211, size = n_pumps)
})
a_pumps = pumps.index[pumps['model'] == 'A']
replace_dates = pd.to_datetime(rng.uniform(pd.Timestamp('2026-01-01').value, pd.Timestamp('2026-06-30').value, size = len(a_pumps))).normalize()
pumps['replace_date'] = pd.NaT
replaced = rng.random(len(a_pumps)) < 0.7
pumps.loc[a_pumps[replaced], 'replace_date'] = replace_dates[replaced]
print(pumps.head())

print('\nГенерация показаний')
corr_values = corr.loc[features, features].values
eigval, eigvec = np.linalg.eigh(corr_values)
corr_values = eigvec @ np.diag(np.clip(eigval, 1e-3, None)) @ eigvec.T
chol = np.linalg.cholesky(corr_values)

doy = dates.dayofyear.values
ambient = 8 + 12 * np.sin(2 * np.pi * (doy - 110) / 365)

records, failures, maintenance = [], [], []
for _, p in pumps.iterrows():
    model, age = p['model'], p['age_years']
    wear = rng.uniform(0, 0.8)
    last_maint = -rng.integers(0, p['maint_period'])
    downtime_left = 0
    for d, date in enumerate(dates):
        if pd.notna(p['replace_date']) and model == 'A' and date >= p['replace_date']:
            model, age, wear = 'C', 0, 0.0
        load = 1 + 0.15 * np.clip((date - load_start) / (load_end - load_start), 0, 1)
        temp_air = ambient[d] + rng.normal(0, 2)
        row = {'date': date, 'pump_id': p['pump_id'], 'model': model, 'age_years': age, 'ambient_temp': round(temp_air, 1)}

        if downtime_left > 0:
            downtime_left -= 1
            row.update({'vibration': abs(rng.normal(0.05, 0.03)), 'motor_current': 0.0, 'bearing_temp': temp_air + rng.normal(3, 1),
                        'flow': 0.0, 'pressure': abs(rng.normal(0.2, 0.1)), 'hours_since_maint': 0, 'status': 'stop'})
            records.append(row)
            continue

        if d - last_maint >= p['maint_period']:
            wear *= 0.3
            last_maint = d
            maintenance.append({'pump_id': p['pump_id'], 'date': date})

        rate = p['wear_rate'] * (0.7 if model == 'C' else 1) * (1 + age / 30)
        wear = min(wear + rate * rng.uniform(0.5, 1.5), 1.0)
        hazard = 0.0002 + 0.03 * wear ** 4 * (1 + 4 * (load - 1))
        failed = rng.random() < hazard

        z = chol @ rng.standard_normal(len(features))
        b = base_values[model]
        for k, f in enumerate(features):
            value = b[f] * (1 + wear_effect[f] * wear ** 2) * (1 + noise_cv[f] * z[k])
            if f == 'bearing_temp':
                value += 0.4 * (temp_air - 15)
            if f in ('flow', 'pressure', 'motor_current'):
                value *= load ** 0.5
            if f == 'vibration' and date >= sensor_date and p.name in sensor_replaced:
                value += 0.8
            row[f] = max(value, 0)
        row['hours_since_maint'] = (d - last_maint) * 24
        row['status'] = 'work'
        records.append(row)

        if failed:
            failures.append({'pump_id': p['pump_id'], 'date': date})
            downtime_left = int(rng.integers(1, 4))
            wear = 0.0
            last_maint = d

data = pd.DataFrame(records)
failures = pd.DataFrame(failures)
maintenance = pd.DataFrame(maintenance)
print(data.shape, 'отказов:', len(failures), 'ТО:', len(maintenance))

print('\nЦелевая переменная')
data['failure_7d'] = 0
for _, f in failures.iterrows():
    mask = (data['pump_id'] == f['pump_id']) & (data['date'] > f['date'] - pd.Timedelta(days=horizon)) & (data['date'] <= f['date']) & (data['status'] == 'work')
    data.loc[mask, 'failure_7d'] = 1
print(data['failure_7d'].value_counts(normalize=True).round(4))

clean = data.copy()

print('\nВнедрение дефектов данных')
defects = []
work = data.index[data['status'] == 'work']

for f in features:
    idx = rng.choice(work, size=int(len(work) * missing_share[f]), replace=False)
    data.loc[idx, f] = np.nan
    defects.append({'type': 'пропуск', 'feature': f, 'count': len(idx)})

idx = rng.choice(work, size=int(len(work) * sentinel_share), replace=False)
data.loc[idx, 'pressure'] = 1000
defects.append({'type': 'заглушка 1000', 'feature': 'pressure', 'count': len(idx)})

idx = rng.choice(work, size=int(len(work) * outlier_share), replace=False)
data.loc[idx, 'vibration'] = data.loc[idx, 'vibration'] * rng.uniform(3, 6, size=len(idx))
defects.append({'type': 'выброс', 'feature': 'vibration', 'count': len(idx)})

dup = data.sample(frac=duplicate_share, random_state=42)
data = pd.concat([data, dup]).sort_values(['pump_id', 'date']).reset_index(drop=True)
defects.append({'type': 'дубликат', 'feature': 'вся строка', 'count': len(dup)})

num = ['ambient_temp'] + features
data[num] = data[num].round(2)
defects = pd.DataFrame(defects)
defects

print('\nСравнение с эталоном')
gen_daily = clean[(clean['status'] == 'work') & (clean['date'] <= train_end)]
gen_cv = (gen_daily.groupby('model')[features].std() / gen_daily.groupby('model')[features].mean()).mean()
pd.DataFrame({'cv_ref': cv, 'cv_gen': gen_cv.round(3)})

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=axes[0])
axes[0].set_title('Эталонный набор')
sns.heatmap(gen_daily[gen_daily['model'] == 'A'][features].corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=axes[1])
axes[1].set_title('Сгенерированный набор (модель A)')
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
week = data[data['status'] == 'work'].groupby('date')[['vibration', 'bearing_temp', 'flow']].median()
for ax, col in zip(axes, week.columns):
    ax.plot(week.index, week[col])
    ax.set_ylabel(col)
for ax in axes:
    for d in ['2025-06-30', '2025-10-01', '2026-01-01', '2026-03-01']:
        ax.axvline(pd.Timestamp(d), color='red', linestyle='--', linewidth=1)
axes[0].set_title('Медианные показания по парку насосов (красные линии: конец обучения и начало сценариев дрейфа)')
plt.show()

data.to_csv('pump_data.csv', index=False)
failures.to_csv('failures.csv', index=False)
maintenance.to_csv('maintenance.csv', index=False)
drift_log.to_csv('drift_log.csv', index=False)
defects.to_csv('defects_log.csv', index=False)
pumps.to_csv('pumps.csv', index=False)
print(data.shape)

print('\n--- ОПИСАТЕЛЬНЫЙ АНАЛИЗ СГЕНЕРИРОВАННОГО НАБОРА ---\n')

work = data[data['status'] == 'work'].copy()
work['pressure'] = work['pressure'].replace(1000, np.nan)

desc = work[features].describe().T
desc['skew'] = work[features].skew()
print(desc[['mean', 'std', 'min', 'max', 'skew']].round(2))

print('\nКачество данных')
outliers = {}
for f in features:
    n = 0
    for m, grp in work.groupby('model'):
        q1, q3 = grp[f].quantile(0.25), grp[f].quantile(0.75)
        iqr = q3 - q1
        n += ((grp[f] < q1 - 1.5 * iqr) | (grp[f] > q3 + 1.5 * iqr)).sum()
    outliers[f] = round(n / work[f].notna().sum() * 100, 2)
quality = pd.DataFrame({
    'missing_%': (data.loc[data['status'] == 'work', features].isna().mean() * 100).round(2),
    'sentinel': (data[features] == 1000).sum(),
    'outliers_%': pd.Series(outliers)})
print(quality)
print('Дубликатов:', data.duplicated().sum())

print('\nПризнаки перед отказом / в норме')
by_target = work.groupby('failure_7d')[features].mean()
print((by_target.loc[1] / by_target.loc[0]).round(3))

print('\nPSI / KS относительно обучающего периода')
def psi(a, b):
    edges = np.unique(np.quantile(a, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.clip(np.histogram(a, edges)[0] / len(a), 1e-4, None)
    q = np.clip(np.histogram(b, edges)[0] / len(b), 1e-4, None)
    return np.sum((q - p) * np.log(q / p))

cw = clean[clean['status'] == 'work']
train = cw[cw['date'] <= train_end]
periods = {'07-09.2025': ('2025-07-01', '2025-09-30'),
           '10-12.2025': ('2025-10-01', '2025-12-31'),
           '01-06.2026': ('2026-01-01', '2026-06-30'),
           '07-12.2026': ('2026-07-01', '2026-12-31')}
rows = {}
for name, (a, b) in periods.items():
    cur = cw[(cw['date'] >= a) & (cw['date'] <= b)]
    rows[name] = {f: f'{psi(train[f], cur[f]):.2f} / {stats.ks_2samp(train[f], cur[f]).statistic:.2f}' for f in features}
print(pd.DataFrame(rows).T)

print('\nДрейф концепции: доля failure_7d = 1 по квартилям вибрации, %')
sr = pumps.loc[sensor_replaced, 'pump_id']
cc = cw[cw['model'].isin(['A', 'B']) & ~cw['pump_id'].isin(sr)].copy()
cc['period'] = np.where(cc['date'] <= train_end, 'train',
                np.where((cc['date'] >= '2026-03-01') & (cc['date'] <= '2026-08-31'), 'load', 'other'))
cc = cc[cc['period'] != 'other']
cc['vib_q'] = pd.qcut(cc.groupby('model')['vibration'].rank(pct=True), 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
print((cc.pivot_table(index='vib_q', columns='period', values='failure_7d', aggfunc='mean', observed=True) * 100).round(2))