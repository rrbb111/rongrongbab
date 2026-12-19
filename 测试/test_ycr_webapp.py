import tempfile
import unittest
from pathlib import Path

from 应用服务.网页服务 import TaskService, production_fields
from 应用服务.engine import SUPPLIER_COLORS
from 应用服务.model_layout import ModelSet, ModelUnavailable, SUPPLIERS, load_models, validate_step_data


def sample_payload(supplier="YCR"):
    return {
        "job": {
            "date": "2026-12-10", "supplier": supplier, "color": "A9",
            "batch": "TEST", "temperature": 21, "humidity": 55,
        },
        "standard": {"L": 50, "a": 1, "b": 2, "gloss": 80, "film": 10},
        "initial": {
            "L": 49, "a": 1.5, "b": 2.5, "gloss": 79, "film": 10,
            "cmc": 1, "visual": "NG",
        },
    }


class YcrOnlyTests(unittest.TestCase):
    def test_only_ycr_is_configured(self):
        self.assertEqual(SUPPLIERS, ("YCR",))
        self.assertEqual(set(SUPPLIER_COLORS), {"YCR"})

    def test_other_supplier_is_rejected(self):
        payload = sample_payload("OTHER")
        with self.assertRaisesRegex(ValueError, "只允许YCR"):
            production_fields(payload)
        with self.assertRaises(ModelUnavailable):
            ModelSet("OTHER")

    def test_ycr_model_manifests_and_files_are_valid(self):
        for generic in (False, True):
            model_set = ModelSet("YCR", generic)
            validate_step_data(model_set)
            classifiers, regressors = load_models(model_set)
            self.assertEqual(len(classifiers), 10)
            self.assertEqual(set(regressors), {"L", "a", "b"})

    def test_task_can_be_saved_without_external_calls(self):
        class NoPlanEngine:
            pass
        with tempfile.TemporaryDirectory() as folder:
            service = TaskService(Path(folder), engine=NoPlanEngine())
            task = service.create(sample_payload())
            self.assertEqual(task["job"]["supplier"], "YCR")
            self.assertTrue(service.db_path.is_file())
            self.assertTrue((Path(folder) / "Excel记录" / f"{task['id']}.xlsx").is_file())


if __name__ == "__main__":
    unittest.main()
