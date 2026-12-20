"""Streamlit app for the used-car regression homework."""

from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from inference import RAW_COLUMNS, predict_prices

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="Оценка стоимости автомобиля", layout="wide")
st.title("Оценка стоимости подержанного автомобиля")


@st.cache_resource
def load_artifact(path):
    with path.open("rb") as file:
        return pickle.load(file)


model_path = HERE / "car_model.pickle"
if not model_path.exists():
    st.error("Файл car_model.pickle отсутствует. Выполните ноутбук и распакуйте ZIP из последней ячейки.")
    st.stop()

artifact = load_artifact(model_path)
predictions_tab, eda_tab, weights_tab = st.tabs(["Прогноз CSV", "Данные", "Коэффициенты"])

with predictions_tab:
    st.write("Загрузите CSV с признаками в формате исходного датасета. Столбец с ценой не нужен.")
    st.download_button("Скачать пример CSV", artifact["example_csv"], "example_cars.csv", "text/csv")
    st.caption("Обязательные столбцы: " + ", ".join(RAW_COLUMNS))
    uploaded = st.file_uploader("CSV с автомобилями", type=["csv"])
    if uploaded is not None:
        try:
            cars = pd.read_csv(uploaded)
            prices = predict_prices(artifact, cars)
            result = cars.assign(predicted_selling_price=prices.round(0).astype("int64"))
            if (prices < 0).any():
                st.warning("У некоторых автомобилей линейная модель дала отрицательный прогноз.")
            st.dataframe(result, hide_index=True)
            st.download_button("Скачать прогнозы", result.to_csv(index=False), "predictions.csv", "text/csv")
        except (ValueError, UnicodeError) as error:
            st.error(str(error))

with eda_tab:
    st.write("Распределения тренировочной выборки после удаления дублей.")
    eda = pd.DataFrame(artifact["eda"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(eda["selling_price"] / 1_000_000, bins=40, color="#316b8d")
    axes[0].set(xlabel="Цена, млн", ylabel="Число автомобилей")
    medians = eda.groupby("year")["selling_price"].median() / 1_000_000
    axes[1].plot(medians.index, medians, color="#316b8d", marker="o", markersize=3)
    axes[1].set(xlabel="Год выпуска", ylabel="Медианная цена, млн")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with weights_tab:
    model = artifact["model"]
    feature_names = model.named_steps["prep"].get_feature_names_out()
    coefficients = pd.Series(model.named_steps["ridge"].coef_, index=feature_names)
    largest = coefficients.loc[coefficients.abs().nlargest(15).index].sort_values()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(largest.index, largest, color=["#a14939" if value < 0 else "#316b8d" for value in largest])
    ax.axvline(0, color="#222222", linewidth=0.7)
    ax.set_xlabel("Коэффициент Ridge")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Числовые признаки стандартизованы. Вес категории показан относительно базовой категории. Коррелирующие признаки могут делить вклад между собой.")
