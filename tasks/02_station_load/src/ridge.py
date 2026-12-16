"""Подготовка признаков и обучение Ridge для месячной оценки."""

import numpy as np


def ridge_statistics(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Рассчитывает статистики после заполнения пропусков средним на обучении."""
    n_rows, n_features = x.shape
    means = np.zeros(n_features, dtype=np.float64)
    scales = np.zeros_like(means)
    for j in range(n_features):
        column = x[:, j]
        if np.isinf(column).any():
            raise ValueError(
                f"Бесконечное значение в признаке Ridge с индексом {j}."
            )
        observed = column[~np.isnan(column)].astype(np.float64)
        if observed.size == 0:
            continue
        means[j] = observed.mean()
        observed -= means[j]
        scales[j] = np.sqrt(np.square(observed).sum() / n_rows)
    if not (np.isfinite(means).all() and np.isfinite(scales).all()):
        raise ValueError("Некорректные статистики признаков Ridge.")
    return means, scales


def ridge_transform(
    x: np.ndarray, means: np.ndarray, scales: np.ndarray
) -> np.ndarray:
    """Стандартизирует значения по обучающей выборке, заменяя пропуски нулями."""
    if np.isinf(x).any():
        raise ValueError("В матрице Ridge обнаружена бесконечность.")
    z = np.zeros(x.shape, dtype=np.float64)
    valid = ~np.isnan(x) & (scales > 0)
    np.subtract(x, means, out=z, where=valid)
    np.divide(z, scales, out=z, where=valid)
    if not np.isfinite(z).all():
        raise ValueError("Не удалось стандартизировать признаки Ridge.")
    return z


def fit_ridge(
    x: np.ndarray, y: np.ndarray, *, alpha: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Решает задачу Ridge по всей обучающей части, ограничивая расход памяти."""
    means, scales = ridge_statistics(x)
    intercept = y.mean(dtype=np.float64)
    gram = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
    cross = np.zeros(x.shape[1], dtype=np.float64)
    batch_size = 50_000
    for start in range(0, len(y), batch_size):
        part = slice(start, start + batch_size)
        z = ridge_transform(x[part], means, scales)
        gram += z.T @ z
        cross += z.T @ (y[part].astype(np.float64) - intercept)
    # После заполнения средним активные признаки имеют второй момент 1.
    np.testing.assert_allclose(
        np.diag(gram) / len(y),
        (scales > 0).astype(float),
        rtol=1e-7,
        atol=1e-9,
    )
    gram += alpha * np.eye(x.shape[1])
    weights = np.linalg.solve(gram, cross)
    assert np.isfinite(weights).all()
    return means, scales, weights, intercept
