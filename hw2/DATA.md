# Данные

Архив Дзена из задания: [zen_dataset.tar.gz](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0), 762 860 607 байт.

## Как подготовить

Из папки `hw2`:

```bash
mkdir -p data/raw
curl -L -o data/raw/zen_dataset.tar.gz "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"
tar -xzf data/raw/zen_dataset.tar.gz -C data/raw
```

Должно получиться так:

```
hw2/data/raw/zen_dataset/
    user_ratings.gz
    item_meta.gz
    item_counts.csv
```

Больше руками ничего делать не надо: подвыборку и разбиение ноутбук строит сам (`models/data.py`), эмбеддинги rubert-tiny2, векторы iALS и списки кладет в `data/cache/`. rubert-tiny2 (`cointegrated/rubert-tiny2`) скачается с Hugging Face при первом запуске. Папка `data/` в `.gitignore`.

## Формат

- `user_ratings.gz`: csv, строка на юзера, `userId`, `trainRatings`, `testRatings`. Оценки лежат python-словарями `{id статьи: оценка}`, оценки 0 и 1, времени нет.
- `item_meta.gz`: csv, `itemId`, `title`, `content`. В фичи идут заголовок и первые 3000 символов текста.
- `item_counts.csv` не используется.

## Подвыборка

Отбор только по train: юзеры, у которых в `trainRatings` минимум 20 единиц, из них случайные 20 000 (сид 42). У выбранных сохраняются все оценки, тестовые тоже, каталог не фильтруется.

| | весь архив | подвыборка |
|---|---|---|
| юзеров | 75 910 | 20 000 |
| статей в каталоге | 104 503 | 104 503 |
| оценок в train (из них единиц) | 42 185 503 (5 792 423) | 12 056 238 (1 676 774) |
| оценок в test (из них единиц) | 9 324 073 (1 157 843) | 2 606 574 (327 884) |
| статей с оценками в train / test | 104 503 / 104 503 | 104 168 / 92 302 |

Под условие про 20 единиц подходят 67 473 юзера из 75 910. У 78 юзеров подвыборки в тесте нет ни одной единицы, в метриках они не участвуют.
