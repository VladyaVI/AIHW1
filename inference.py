"""Shared car feature preparation for training and Streamlit prediction."""

import re

import numpy as np
import pandas as pd

TARGET = "selling_price"
RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
]
NUMERIC = [
    "year", "km_driven", "mileage", "engine", "max_power", "torque",
    "max_torque_rpm", "seats",
]
CATEGORICAL = ["name", "fuel", "seller_type", "transmission", "owner", "seats"]
NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
NUMERIC_PREFIX = rf"^\s*({NUMBER})"
RPM = re.compile(rf"(?:@|\bat\b)\s*({NUMBER})(?:\s*[-~–—]\s*({NUMBER}))?")


def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    text = str(value).lower().replace(",", "")
    first = re.match(NUMERIC_PREFIX, text)
    if first is None:
        return np.nan, np.nan

    torque = float(first.group(1))
    if re.search(r"kg\s*f?\s*[·.*-]?\s*m", text):
        torque *= 9.80665

    # Берём верхнюю границу плато. Для «4000 +/- 500» берём номинальные 4000.
    rpm = RPM.search(text, first.end())
    return torque, float(rpm.group(2) or rpm.group(1)) if rpm else np.nan


def parse_measurements(frame):
    result = frame.copy()
    for column in ("mileage", "engine", "max_power"):
        text = result[column].astype("string")
        values = text.str.extract(NUMERIC_PREFIX, expand=False)
        result[column] = pd.to_numeric(values, errors="coerce").astype(float)
    torque = result["torque"].map(parse_torque).tolist()
    result[["torque", "max_torque_rpm"]] = pd.DataFrame(
        torque, index=result.index, columns=["torque", "max_torque_rpm"], dtype=float
    )
    for column in ("year", "km_driven", "seats"):
        result[column] = pd.to_numeric(result[column], errors="coerce").astype(float)
    return result


def category_features(parsed):
    result = parsed.copy()
    names = result["name"].astype("string").str.strip().str.lower()
    brand = names.str.extract(r"^(land rover|aston martin|\S+)", expand=False)
    result["name"] = brand.fillna("неизвестно").astype(object)
    # В sklearn категории одного признака должны иметь одинаковый тип.
    result["seats"] = result["seats"].round().astype("Int64").astype("string")
    for column in CATEGORICAL:
        text = result[column].astype("string").str.strip()
        result[column] = text.replace("", pd.NA).fillna("неизвестно").astype(object)
    return result


def engineered_features(parsed):
    result = category_features(parsed)
    age = 2020 - parsed["year"]  # 2020 — фиксированная точка отсчёта для этого набора.
    result["age_squared"] = age ** 2
    result["log_km"] = np.log1p(parsed["km_driven"].clip(lower=0))
    litres = parsed["engine"].where(parsed["engine"] > 0) / 1000
    result["power_per_litre"] = parsed["max_power"] / litres
    result["torque_per_litre"] = parsed["torque"] / litres
    result["power_squared"] = (parsed["max_power"] / 100) ** 2
    result["automatic_power"] = parsed["max_power"] * result["transmission"].eq("Automatic")
    names = parsed["name"].astype("string").str.strip().str.lower()
    names = names.str.replace(r"^(land rover|aston martin)", lambda m: m[0].replace(" ", "-"), regex=True)
    result["model_family"] = names.str.split().str[:2].str.join(" ").fillna("неизвестно").astype(object)
    result["third_or_later_owner"] = result["owner"].isin(
        ["Third Owner", "Fourth & Above Owner"]
    ).astype(int)
    result["specifications_missing"] = parsed[["engine", "max_power", "torque"]].isna().any(axis=1).astype(int)
    return result


def predict_prices(artifact, raw):
    missing = [column for column in RAW_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError("Отсутствуют столбцы: " + ", ".join(missing))
    if raw.empty:
        raise ValueError("CSV должен содержать хотя бы одну строку.")
    frame = raw[RAW_COLUMNS]
    for column in ("year", "km_driven"):
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"В столбце {column} должны быть неотрицательные числа.")
    parsed = parse_measurements(frame)
    prepared = engineered_features(parsed) if artifact["feature_engineering"] else category_features(parsed)
    return artifact["model"].predict(prepared)
