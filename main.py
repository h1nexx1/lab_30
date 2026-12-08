
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Генерация фиктивных данных (если реальных нет)
data = {
    'text': ["Хорошая игра", "Не понравилась игра", "Отличная графика",
             "Проблема с производительностью", "Замечательная атмосфера",
             "Играл бы еще", "Игра тормозит", "Атмосфера ужасная"],
    'label': [1, 0, 1, 0, 1, 1, 0, 0]  # 1 - positive, 0 - negative
}
df = pd.DataFrame(data)

# Шаг 1: очистка данных
df = df.dropna(subset=['text', 'label'])
df['text'] = df['text'].str.strip().str.lower()
df = df[df['text'] != '']

# Проверка наличия противоречивых меток
if (df.groupby('text')['label'].nunique() > 1).any():
    raise ValueError('Исправьте противоречивую разметку')

# Убираем дубликаты
df = df.drop_duplicates('text')

# Проверка минимально необходимого количества классов
if set(df['label']) != {0, 1} or df['label'].value_counts().min() < 8:
    raise ValueError('Нужно минимум 8 примеров каждого класса')

# Сохраняем очищенные данные
df.to_csv('clean.csv', index=False)
print(f'Чистые строки: {len(df)}')

# Шаг 2: разделение данных на тренировочную и тестовую выборки
Xtr, Xte, ytr, yte = train_test_split(
    df['text'], df['label'], test_size=0.25, stratify=df['label'], random_state=42)

# Создание и обучение модели
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), 
                      LogisticRegression(max_iter=1000, random_state=42))
model.fit(Xtr, ytr)

# Прогнозирование и оценка точности
pred = model.predict(Xte)
score = accuracy_score(yte, pred)
cm = confusion_matrix(yte, pred, labels=[0, 1])

# Запись метрик в файл
result = f'Accuracy: {score:.3f}\nMatrix:\n{cm}\n'
with open('metrics.txt', 'w') as file:
    file.write(result)

# Сохранение модели
joblib.dump(model, 'model.joblib')
