import numpy as np
import pandas as pd
from src.utils import RoutedSensorEnsemblePredictor, routed_sensor_ensemble_proba

class FakeClassifier:
    classes_ = np.array(["Forehead - scratch", "non_bfrb"])
    def __init__(self, proba):
        self.proba = np.array([proba], dtype=np.float32)
    def predict_proba(self, frame):
        return self.proba

def test_routed_proba_uses_imu_when_sensors_missing():
    routed = routed_sensor_ensemble_proba(
        [[0.9, 0.1], [0.9, 0.1]], [[0.2, 0.8], [0.2, 0.8]], [True, False], 1.0
    )
    assert np.allclose(routed[0], [0.9, 0.1], atol=1e-6)
    assert np.allclose(routed[1], [0.2, 0.8], atol=1e-6)

def test_predictor_maps_non_bfrb_and_routes_missing_sensors():
    predictor = RoutedSensorEnsemblePredictor(
        FakeClassifier([0.9, 0.1]), FakeClassifier([0.2, 0.8]), 1.0
    )
    frame = pd.DataFrame({"acc_x": [0.0], "thm_1": [np.nan], "tof_1_v0": [np.nan]})
    assert predictor(frame) == "Text on phone"
    frame.loc[0, "thm_1"] = 30.0
    assert predictor(frame) == "Forehead - scratch"
