import pandas as pd
import joblib
import io
from catboost import CatBoostClassifier
from fastapi import FastAPI, UploadFile, File, HTTPException, status
import numpy as np 
# Инициализируем приложение FastAPI
app = FastAPI(
title="API для прогноза риска сердечного приступа",
description="Загрузите CSV файл с данными пациентов для получения прогноза риска сердечного приступа(0 - риск низкий, 1 - риск высокий)."
)
# Загрузим модель при старте приложения (модель загружается один раз при запуске приложения, а не при каждом запросе)
try:
    model_filename = 'catboostclassifier.joblib'
    model = joblib.load(model_filename)
    model_features = model.feature_name_ if hasattr(model, 'feature_name_') else None
    print(f"✅ Модель '{model_filename}' успешно загружена.")
except FileNotFoundError:
    raise RuntimeError(f"❌ Файл модели '{model_filename}' не найден. Убедитесь, что он находится в той же папке.")
except Exception as e:
    raise RuntimeError(f"❌ Ошибка при загрузке модели: {e}")
# Создадим конечную точку (endpoint) для прогноза
@app.post("/predict")
async def predict_heart_risk(file: UploadFile = File(...)):
    # Проверяем формат загружаемого в приложение файла (расширение файла должно быть '.csv'), в случае ошибки (исключения) сообщаем о ней
    if not file.filename.endswith('.csv'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Неверный формат файла. Пожалуйста, загрузите .csv файл."
        )

    try:
        # Читаем содержимое загруженного файла, указав на требуемую кодировку значений
        contents = await file.read()
        buffer = io.StringIO(contents.decode('utf-8'))
        # Преобразуем содержание загруженного файла в датафрейм
        data_to_predict = pd.read_csv(buffer)

        # Входные данные для предсказания должны пройти ту же самую обработку, что и данные, на которых обучалась модель.
        # Удаление 'id', если этот столбец есть в загруженном файле 
        if 'id' in data_to_predict.columns:
            data_to_predict = data_to_predict.drop('id', axis=1)
         
        # Проверяем совпадение порядка расположения и названий столбцов в загруженном файле с порядком и названиями столбцов
        # тренировочной выборки, на данных которой обучалась модель. Если 'model_features' не определен, 
        # то это потенциальная точка ошибки.
        if model_features is not None:
            # Проверяем, что все необходимые признаки присутствуют в загруженном файле и сообщаем об ошибке, если это не так
            missing_cols = set(model_features) - set(data_to_predict.columns)
            if missing_cols:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Отсутствуют следующие необходимые признаки: {', '.join(missing_cols)}"
                )
            # Проверяем правильность (соответствие тренировочной выборке) порядка расположения признаков в загруженном файле
            data_to_predict = data_to_predict[model_features]
        else:
            # Если model_features не доступен, то это более рискованный путь.
            # Предполагаем, что входные колонки УЖЕ в правильном порядке и количестве.
            print("Предупреждение: Не удалось получить список признаков из модели. Предполагается, что порядок и названия признаков во входном CSV файле совпадают с обучающими.")

        # Получаем результат работы приложения - прогноз риска сердечного приступа
        predictions = model.predict(data_to_predict)

        # Возвращаем результат в формате JSON
        return {"predictions": predictions.tolist()}
    
    except pd.errors.EmptyDataError:
        # Сообщаем об ошибке запроса: пустом загруженном файле
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Пустой CSV файл."
        )
    
    except KeyError as ke:
        # Сообщаем об ошибке запроса: неправильных названиях или порядке столбцов в загруженном файле
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Ошибка в названиях колонок или их отсутствии: {ke}. Убедитесь, что CSV файл содержит все необходимые признаки."
        )
    
    except Exception as e:
        # Ловим любые другие непредвиденные ошибки
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Произошла ошибка при обработке файла: {e}"
        )

# Создаём простую корневую точку для проверки доступности API
@app.get("/")
async def root():
    return {"message": "API для предсказания риска сердечного приступа работает. Используйте /predict для отправки данных."}
