"""Проверки подготовки признаков для Ridge без обучения модели."""

import numpy as np
import pytest
from src.ridge import ridge_statistics, ridge_transform


def test_training_statistics_with_missing_values() -> None:
    """Пропуски заполняются средним, пустые и постоянные столбцы дают нули."""
    x = np.array(
        [[1.0, 5.0, np.nan], [3.0, 5.0, np.nan], [np.nan, 5.0, np.nan]]
    )
    means, scales = ridge_statistics(x)
    np.testing.assert_allclose(means, [2.0, 5.0, 0.0])
    np.testing.assert_allclose(scales, [np.sqrt(2 / 3), 0.0, 0.0])
    transformed = ridge_transform(x, means, scales)
    np.testing.assert_allclose(transformed[:, 1:], 0.0)
    assert transformed[2, 0] == 0.0


def test_transform_uses_training_scale() -> None:
    """Проверочная выборка преобразуется с обучающими параметрами."""
    means, scales = ridge_statistics(np.array([[2.0], [6.0]]))
    values = np.array([[10.0], [np.nan]])
    np.testing.assert_allclose(
        ridge_transform(values, means, scales), [[3.0], [0.0]]
    )


def test_infinite_values_rejected() -> None:
    """Бесконечность не интерпретируется как пропуск."""
    with pytest.raises(ValueError, match="Бесконечное значение"):
        ridge_statistics(np.array([[1.0], [np.inf]]))
