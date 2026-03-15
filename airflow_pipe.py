import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import root_mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator
import requests
from pathlib import Path
import os
from datetime import timedelta
from train_model import train

def download_data():
    # Ссылка на данные о велосипедах
    df = pd.read_csv('https://raw.githubusercontent.com/ArjunKS474/Bike-Price-Prediction/main/Bike%20Prices.csv')
    # Переименовываем колонки для совместимости
    df = df.rename(columns={
        'Selling_Price': 'Price(euro)',
        'KM_Driven': 'Distance',
        'Year': 'Year'
    })
    # Добавляем недостающие колонки
    df['Make'] = df['Brand']
    df['Model'] = df['Model']
    df['Style'] = 'Standard'
    df['Fuel_type'] = 'Petrol'
    df['Transmission'] = 'Manual'
    df['Engine_capacity(cm3)'] = 150
    
    df.to_csv("bikes.csv", index=False)
    print("Загружено велосипедов: ", df.shape)
    return df

def clear_data():
    df = pd.read_csv("bikes.csv")
    
    cat_columns = ['Make', 'Model', 'Style', 'Fuel_type', 'Transmission']
    num_columns = ['Year', 'Distance', 'Engine_capacity(cm3)', 'Price(euro)']
    
    # Очистка данных
    df = df[df.Year >= 2000]
    df = df[df.Distance <= 50000]
    df = df[df["Price(euro)"] >= 50]
    df = df[df["Price(euro)"] <= 10000]
    
    df = df.reset_index(drop=True)  
    ordinal = OrdinalEncoder()
    ordinal.fit(df[cat_columns])
    Ordinal_encoded = ordinal.transform(df[cat_columns])
    df_ordinal = pd.DataFrame(Ordinal_encoded, columns=cat_columns)
    df[cat_columns] = df_ordinal[cat_columns]
    df.to_csv('df_clear.csv')
    print("Очищено велосипедов: ", df.shape)
    return True

dag = DAG(
    dag_id="bike_price_prediction",
    start_date=datetime(2025, 2, 3),
    concurrency=4,
    schedule_interval=timedelta(minutes=5),
    max_active_runs=1,
    catchup=False,
)

download_task = PythonOperator(python_callable=download_data, task_id="download_bikes", dag=dag)
clear_task = PythonOperator(python_callable=clear_data, task_id="clear_bikes", dag=dag)
train_task = PythonOperator(python_callable=train, task_id="train_bikes", dag=dag)

download_task >> clear_task >> train_task
