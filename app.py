from flask import Flask, render_template, request
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pickle
import os

app = Flask(__name__)

# ==========================================
# Создаем папку static если ее нет
# ==========================================

os.makedirs("static", exist_ok=True)

# ==========================================
# Загружаем датасет
# ==========================================

iris = load_iris()

# ==========================================
# Проверка дисбаланса классов
# ==========================================

unique, counts = np.unique(
    iris.target,
    return_counts=True
)

class_distribution = {}

for cls, count in zip(unique, counts):
    class_distribution[
        iris.target_names[cls]
    ] = int(count)

min_count = min(class_distribution.values())
max_count = max(class_distribution.values())

if max_count / min_count > 1.5:
    imbalance_message = "Обнаружен дисбаланс классов"
else:
    imbalance_message = (
        "Дисбаланс классов отсутствует. "
        "Все классы представлены равномерно."
    )

# ==========================================
# Деление выборки
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    iris.data,
    iris.target,
    test_size=0.2,
    random_state=42
)

# ==========================================
# Модели
# ==========================================

models = {
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000)
}

results = {}
trained_models = {}

# ==========================================
# Обучение и сравнение моделей
# ==========================================

for name, model in models.items():

    scores = cross_val_score(
        model,
        iris.data,
        iris.target,
        cv=5
    )

    accuracy = scores.mean()

    results[name] = round(
        accuracy * 100,
        2
    )

    model.fit(X_train, y_train)

    trained_models[name] = model

# ==========================================
# Выбор лучшей модели
# ==========================================

best_model_name = max(
    results,
    key=results.get
)

best_model = trained_models[
    best_model_name
]

best_accuracy = results[
    best_model_name
]

# ==========================================
# Сохранение модели
# ==========================================

with open(
    "iris_model.pkl",
    "wb"
) as f:
    pickle.dump(
        best_model,
        f
    )

# ==========================================
# График сравнения моделей
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    list(results.keys()),
    list(results.values())
)

plt.title("Сравнение моделей")
plt.ylabel("Accuracy (%)")

plt.tight_layout()

plt.savefig(
    "static/accuracy_chart.png"
)

plt.close()

# ==========================================
# Матрица ошибок
# ==========================================

y_pred = best_model.predict(
    X_test
)

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(6, 5))

plt.imshow(cm)

plt.colorbar()

plt.xticks(
    range(3),
    iris.target_names
)

plt.yticks(
    range(3),
    iris.target_names
)

plt.xlabel(
    "Предсказанный класс"
)

plt.ylabel(
    "Истинный класс"
)

for i in range(3):
    for j in range(3):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    "static/confusion_matrix.png"
)

plt.close()

# ==========================================
# Classification Report
# ==========================================

report = classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names,
    output_dict=True
)

report_rows = []

for cls in iris.target_names:

    report_rows.append({
        "class": cls,
        "precision": round(
            report[cls]["precision"],
            3
        ),
        "recall": round(
            report[cls]["recall"],
            3
        ),
        "f1": round(
            report[cls]["f1-score"],
            3
        ),
        "support": int(
            report[cls]["support"]
        )
    })

# ==========================================
# Главная страница
# ==========================================

@app.route(
    "/",
    methods=["GET", "POST"]
)
def index():

    prediction = None

    if request.method == "POST":

        values = [
            float(request.form["f1"]),
            float(request.form["f2"]),
            float(request.form["f3"]),
            float(request.form["f4"])
        ]

        with open(
            "iris_model.pkl",
            "rb"
        ) as f:

            model = pickle.load(f)

        pred = model.predict(
            [values]
        )[0]

        prediction = (
            iris.target_names[pred]
        )

    return render_template(
        "index.html",
        prediction=prediction,
        results=results,
        best_model_name=best_model_name,
        best_accuracy=best_accuracy,
        report_rows=report_rows,
        class_distribution=class_distribution,
        imbalance_message=imbalance_message
    )

# ==========================================
# Запуск
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)