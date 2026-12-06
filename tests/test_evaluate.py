"""Unit tests for evaluation metrics."""

import numpy as np
import pytest

from liquidity_predictor.model.evaluate import evaluate_predictions


def test_evaluate_predictions_mape_and_directional_accuracy() -> None:
    # Real: 100 -> 200; Pred: 110 -> 180
    # Percentage errors: |100-110|/100 = 10%, |200-180|/200 = 10% => MAPE = 10.0%, Accuracy = 90.0%
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 180.0])
    baseline_prev = np.array([90.0, 210.0])  # (+, -) vs (+, -) -> 100% directional accuracy

    res = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        baseline_prev=baseline_prev,
        lower_band=np.array([95.0, 190.0]),
        upper_band=np.array([115.0, 210.0]),
    )
    assert res.mae == pytest.approx(15.0)
    assert res.rmse == pytest.approx(np.sqrt((10**2 + 20**2) / 2), rel=1e-4)
    assert res.mape_pct == pytest.approx(10.0, rel=1e-4)
    assert res.accuracy_pct == pytest.approx(90.0, rel=1e-4)
    assert res.directional_accuracy_pct == pytest.approx(100.0)
    assert res.band_coverage_pct == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        (["bad", "2"], [1.0, 2.0]),
        ([1.0, 2.0], [1.0]),
        ([1.0, float("nan")], [1.0, 2.0]),
        ([], []),
    ],
)
def test_evaluate_predictions_rejects_invalid_inputs(y_true, y_pred) -> None:
    with pytest.raises(ValueError):
        evaluate_predictions(y_true=y_true, y_pred=y_pred)
