
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

def prepare_data(csv_file):
    df = pd.read_csv(csv_file).dropna(subset=['text', 'label'])
    df['text'] = df['text'].str.strip().str.lower()
    df = df[df['text'] != '']
    
    # Проверка наличия противоречивых меток для одного текста
    if (df.groupby('text')['label'].nunique() > 1).any():
        raise ValueError('Исправьте противоречивую разметку')
    
    # Убираем дубликаты по тексту
    df = df.drop_duplicates('text')
    
    # Проверяем наличие обоих классов и достаточное количество примеров
    if set(df['label']) != {0, 1} or df['label'].value_counts().min() < 8:
        raise ValueError('Нужно минимум 8 примеров каждого класса')
    
    return df

def train_and_save_model(train_texts, train_labels, test_texts, test_labels):
    # Создаем pipeline с векторизацией и логистической регрессией
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),  
        LogisticRegression(max_iter=1000, random_state=42)
    )
    
    # Обучение модели
    model.fit(train_texts, train_labels)
    
    # Предсказания на тестовых данных
    predictions = model.predict(test_texts)
    
    # Вычисление точности и матрицы путаницы
    score = accuracy_score(test_labels, predictions)
    cm = confusion_matrix(test_labels, predictions, labels=[0, 1])
    
    # Запись метрик в файл
    result = f'Accuracy: {score:.3f}\nMatrix:\n{cm}'
    with open('metrics.txt', 'w') as file:
        file.write(result)
    
    # Сохранение модели в joblib
    joblib.dump(model, 'model.joblib')

# Чтение подготовленных данных
df = prepare_data('clean.csv')

# Разделение данных на тренировочную и тестовую части
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.25, stratify=df['label'], random_state=42
)

# Обучение и сохранение модели
train_and_save_model(X_train, y_train, X_test, y_test)


# Код для predict.py (не входит в основной main.py)
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def load_predict_model():
    # Загрузка сохраненной модели
    model = joblib.load('model.joblib')
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))  # Используем тот же векторизатор
    classifier = LogisticRegression(random_state=42)
    
    # Распаковка модели
    classifier.coef_ = model[-1].coef_
    classifier.intercept_ = model[-1].intercept_
    vectorizer.vocabulary_ = model[0].vocabulary_
    vectorizer.stop_words_ = model[0].stop_words_
    
    return vectorizer, classifier

def predict_messages(vectorizer, classifier, texts):
    # Преобразование новых сообщений
    transformed_texts = vectorizer.transform(texts)
    # Прогнозирование меток
    predicted_labels = classifier.predict(transformed_texts)
    return predicted_labels

# Пример использования предсказательной модели
if __name__ == "__main__":
    # Загружаем предобученную модель
    vectorizer, classifier = load_predict_model()
    
    # Тестируем модель на примере двух сообщений
    sample_texts = ["Отличный сервис!", "Очень разочарован качеством"]
    predictions = predict_messages(vectorizer, classifier, sample_texts)
    
    print("Предсказания:", predictions)


# Файл readme.md (не является частью Python-кода, но важен для сдачи проекта)

# Интеллектуальный помощник: README

## Описание проекта

Этот проект представляет собой прототип интеллектуального помощника, который помогает пользователям направлять запросы в службу поддержки в зависимости от содержания сообщения. Помощник классифицирует сообщения пользователей на две категории:
- positive (позитивные отзывы)
- negative (негативные отзывы)

---

## Цель проекта

Разработать воспроизводимый проект с обучаемой моделью машинного обучения, способной анализировать короткие текстовые сообщения и рекомендовать пользователю наиболее подходящее место обращения в службе поддержки.

---

## Структура проекта

Проект состоит из следующих компонентов:

- **data/** — каталог для хранения файлов с размеченными данными
- **src/** — основная рабочая директория проекта
  - **main.py** — основной скрипт подготовки данных и обучения модели
  - **predict.py** — модуль для загрузки и тестирования готовой модели
- **requirements.txt** — файл зависимостей проекта
- **Dockerfile** — конфигурационный файл Docker-образа (если использовался)
- **model.joblib** — сохраненная модель классификации
- **metrics.txt** — файл с результатами оценки модели

---

## Установка зависимостей

Для запуска проекта установите необходимые пакеты:

pip install -r requirements.txt


---

## Запуск проекта

### Подготовка данных

1. Скачайте размеченные данные в формате CSV и поместите их в директорию `data/`.
2. Запустите скрипт подготовки данных:

python src/main.py


### Обучение модели

После успешного завершения подготовки данных, модель автоматически обучится и результаты оценки точности сохранятся в файл `metrics.txt`.

### Использование готовой модели

Чтобы протестировать модель, выполните:

python src/predict.py


---

## Метрики и ограничения

- **Метрика:** точность (accuracy)
- **Источник данных:** синтетический датасет отзывов
- **Ограничения:** модель предназначена исключительно для демонстрации концепции и требует дальнейшего улучшения и расширения.

---

## Документация

Подробнее о процессе разработки и используемых технологиях можно найти в комментариях к коду и документации моделей.

---

## Лицензия

Этот проект распространяется под лицензией MIT.

---

## Контакты

Студент группы ИИ-13: [ФИО студента]  
Преподаватель: Валерия Станиславовна Дрыгваль
