import unittest
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from base_utils import SequenceExtractor, build_submission_frame, evaluate_holdout


GESTURES = [f"gesture_{index}" for index in range(1, 9)]
CLASSES = GESTURES + ["non_bfrb"]


class CMIEightGesturePlusNonTargetSmokeTests(unittest.TestCase):
    def test_train_holdout_keep_non_target_and_nine_class_order(self):
        rows = []
        for partition in ("train", "holdout"):
            for label in CLASSES:
                rows.append({
                    "partition": partition,
                    "sequence_id": f"{partition}_{label}",
                    "is_target": int(label != "non_bfrb"),
                    "bfrb": label,
                })
        data = pd.DataFrame(rows)
        extractor = SequenceExtractor(finetuning_label_column="bfrb")
        self.assertEqual(extractor.finetuning_source, "all")
        for partition in ("train", "holdout"):
            frame = data.loc[data["partition"].eq(partition)].copy()
            selected = extractor.select_finetuning_sequences(frame, frame)
            self.assertIn("non_bfrb", set(selected["bfrb"]))
            self.assertEqual(set(selected["bfrb"]), set(CLASSES))
            encoder = LabelEncoder().fit(selected.drop_duplicates("sequence_id")["bfrb"])
            self.assertEqual(len(encoder.classes_), 9)

    def test_pretraining_notebook_search_configuration_finetunes_all_sources(self):
        root = Path(__file__).resolve().parents[1]
        generator = (root / "scripts" / "create_pretraining_notebook.py").read_text(encoding="utf-8")
        search_config = (root / "scripts" / "pretraining_search_configuration.py").read_text(encoding="utf-8")
        self.assertIn("FINETUNING_SOURCE = 'all'", generator)
        self.assertIn("'estimator__extractor__finetuning_source': ['all']", search_config)

    def test_network_head_and_saved_class_order_are_nine_wide(self):
        encoder = LabelEncoder().fit(CLASSES)
        source_root = Path(__file__).resolve().parents[1] / "src"
        utility_source = (source_root / "utils.py").read_text(encoding="utf-8")
        network_class = utility_source.split("class MultiBranchTSAINet", 1)[1].split("\nclass ", 1)[0]
        self.assertIn("head_blocks.append(nn.Linear(in_h, int(n_classes)))", network_class)
        model_source = (source_root / "multibranch_utils.py").read_text(encoding="utf-8")
        self.assertIn("time_series_shapes, static_shapes, len(self.classes_)", model_source)
        utility_source += (source_root / "utils.py").read_text(encoding="utf-8")
        self.assertIn('"classes": classes', utility_source)
        self.assertIn('est.le_.classes_ = np.asarray(classes, dtype=object)', utility_source)
        try:
            import torch
            from utils import MultiBranchTSAINet
        except ImportError:
            torch = None
        if torch is not None:
            model = MultiBranchTSAINet(branch_specs={}, static_dim=0, n_classes=len(encoder.classes_))
            logits = model.classifier(torch.zeros((2, model.classifier[0].in_features), dtype=torch.float32))
            self.assertEqual(tuple(logits.shape), (2, 9))
            self.assertEqual(model.classifier[-1].out_features, 9)
        restored_order = LabelEncoder().fit(encoder.classes_).classes_
        np.testing.assert_array_equal(restored_order, encoder.classes_)

    def test_holdout_reports_competition_and_all_class_metrics(self):
        labels = CLASSES
        truth = pd.DataFrame({
            "sequence_id": [f"s{i}" for i in range(9)],
            "bfrb": labels,
            "is_target": [1] * 8 + [0],
        })
        result = evaluate_holdout(truth, np.asarray(labels), verbose=False)
        self.assertEqual(result["competition_score"], 1.0)
        self.assertEqual(result["binary_f1"], 1.0)
        self.assertEqual(result["gesture_f1"], 1.0)
        self.assertEqual(result["overall_macro_f1"], 1.0)

    def test_dummy_submission_has_competition_schema_and_non_target_label(self):
        submission = build_submission_frame(
            ["s1", "s2"], ["gesture_1", "non_bfrb"],
            valid_gestures=GESTURES + ["Non-Target"],
        )
        self.assertEqual(list(submission.columns), ["sequence_id", "gesture"])
        self.assertEqual(submission["gesture"].tolist(), ["gesture_1", "Non-Target"])


if __name__ == "__main__":
    unittest.main()
