# Система мониторинга качества ML-модели предиктивного обслуживания насосов

Курсовая работа. Синтетический набор данных парка центробежных насосов (калибровка по Pump Sensor Data, Kaggle) и система мониторинга дрейфа данных и качества модели

## Запуск
1. Скачать sensor.csv
https://www.kaggle.com/datasets/nphantawee/pump-sensor-data
2. pip install -r requirements.txt
3. python generator.py – генерация данных
4. python prepare.py – очистка и разделение на обучение и эксплуатацию
5. python train_model.py - обучение модели методом Random Forest, выбор порога и сохранение эталона для мониторинга