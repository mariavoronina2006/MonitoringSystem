import pandas as pd 
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, roc_auc_score

features = ['vibration', 'motor_current', 'bearing_temp', 'flow', 'pressure',
            'age_years', 'ambient_temp', 'hours_since_maint',
            'vibration_r7', 'motor_current_r7', 'bearing_temp_r7', 'flow_r7', 'pressure_r7',
            'vib_r7_rel', 'vib_trend']
val_start = '2025-06-01'

def make_X(df):
    model_col = pd.Categorical(df['model'], categories = ['A', 'B', 'C'])
    dummies = pd.get_dummies(model_col, prefix = 'model', dtype = int)
    dummies.index = df.index
    return pd.concat([df[features], dummies], axis = 1)

def print_metrics(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    print('Точность presicion: ', round(precision_score(y_true, pred), 3))
    print('Полнота recall: ', round(recall_score(y_true, pred), 3))
    print('F1: ', round(f1_score(y_true, pred), 3))
    print('PR-AUC: ', round(average_precision_score(y_true, proba), 3))
    print('ROC-AUC: ', round(roc_auc_score(y_true, proba), 3))

def main():
    print('\n--- ЗАГРУЗКА ДАННЫХ ---\n')
    train = pd.read_csv('train.csv', parse_dates=['date'])
    print('размер: ', train.shape)
    print('Доля отказов: ', round(train['failure_7d'].mean() * 100, 2), '%')

    X = make_X(train)
    y = train['failure_7d']
    print('Признаки: ', X.columns.tolist())

    print('\n--- РАЗДЕЛЕНИЕ НА ОБУЧЕНИЕ И ВАЛИДАЦИЮ ---\n')

    is_val = train['date'] >= val_start
    X_tr, y_tr = X[~is_val], y[~is_val]
    X_val, y_val = X[is_val], y[is_val]
    print('Обучение: ', len(X_tr), 'Валидация: ', len(X_val))

    print('\n--- ОБУЧЕНИЕ ---\n')

    model = RandomForestClassifier(n_estimators=300, max_depth=8, class_weight='balanced',
                                   random_state=7, n_jobs=-1)
    
    model.fit(X_tr, y_tr)
    proba_val = model.predict_proba(X_val)[:, 1]

    print('\n--- ВЫБОР ПОРОГА ---\n')
    thresholds = np.arange(0.1, 0.9, 0.05)
    f1s = [f1_score(y_val, proba_val >= t) for t in thresholds]
    threshold = round(thresholds[np.argmax(f1s)], 2)
    print('Лучший порог по F1: ', threshold)

    print('\n--- КАЧЕСТВО НА ВАЛИДАЦИИ ---\n')

    print_metrics(y_val, proba_val, threshold)

    print('\n--- ВАЖНОСТЬ ПРИЗНАКОВ ---\n')

    importance = pd.Series(model.feature_importances_, index = X.columns).sort_values(ascending = False)
    print(importance.round(3))

    print('\n--- ФИНАЛЬНАЯ МОДЕЛЬ И ЭТАЛОН ---\n')
    model.fit(X, y)
    train['proba'] = model.predict_proba(X)[:, 1]
    train['pred'] = (train['proba'] >= threshold).astype(int)

    joblib.dump({'model': model, 'threshold': threshold}, 'model.pkl')
    train.to_csv('reference.csv', index = False)
    print('Сохранено: model.pkl, reference.csv')

if __name__ == '__main__':
    main()

