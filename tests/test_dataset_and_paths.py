"""The tool list, the labels, the model configs and the file paths have to agree with each other."""

from __future__ import annotations

import re
import unittest
from collections import Counter

import yaml

from src.config import load_config, load_zones
from src.paths import DEFAULT_CONFIG_PATH, DEMO_REFERENCE, DEMO_VIDEO, DEMO_ZONES, PROJECT_ROOT, read_image, resolve_path
from src.tool_catalog import CATEGORY_LABELS, CLASS_NAMES, TOOLS

RAW = PROJECT_ROOT / "data" / "mta_dataset_raw"


class DatasetTests(unittest.TestCase):
    def test_configs_list_the_same_classes(self) -> None:
        for name in ("mta_yolo_train.yaml", "mta_yolo_data.yaml"):
            data = yaml.safe_load((PROJECT_ROOT / "configs" / name).read_text(encoding="utf-8"))
            self.assertEqual([data["names"][i] for i in range(len(data["names"]))], list(CLASS_NAMES), name)

    def test_every_tool_is_complete(self) -> None:
        for cls in CLASS_NAMES:
            self.assertIn(TOOLS[cls].category, CATEGORY_LABELS)
            self.assertTrue((PROJECT_ROOT / "assets" / "tools" / f"{cls}.png").is_file(), cls)
            self.assertTrue(list((PROJECT_ROOT / "data" / "mta_cutouts" / cls).glob("*.webp")), cls)

    def test_every_photo_is_labelled_and_every_class_used(self) -> None:
        used: Counter = Counter()
        photos = sorted((RAW / "images").rglob("*.jpg"))
        self.assertTrue(photos)
        for photo in photos:
            label = RAW / "labels" / photo.parent.name / f"{photo.stem}.txt"
            self.assertTrue(label.is_file(), f"etiket yok: {photo.name}")
            for line in label.read_text(encoding="utf-8").split("\n"):
                if not line.strip():
                    continue
                cls, xc, yc, w, h = line.split()
                used[int(cls)] += 1
                for low, high in ((float(xc) - float(w) / 2, float(xc) + float(w) / 2),
                                  (float(yc) - float(h) / 2, float(yc) + float(h) / 2)):
                    self.assertTrue(-0.002 <= low < high <= 1.002, f"{label.name}: {line}")
        self.assertEqual(sorted(used), list(range(len(CLASS_NAMES))))

    def test_model_knows_every_tool(self) -> None:
        try:
            from src.detectors import YOLODetector

            detector = YOLODetector(weights_path="models/mta_best.pt", free_placement=True)
        except ImportError:
            self.skipTest("ultralytics kurulu değil")
        self.assertEqual(list(detector.class_names), list(CLASS_NAMES))


class PathTests(unittest.TestCase):
    def test_default_config_points_to_existing_files(self) -> None:
        cfg = load_config(DEFAULT_CONFIG_PATH)
        for path in (cfg.zones_path, cfg.reference_path, cfg.yolo_weights, DEMO_VIDEO, DEMO_ZONES, DEMO_REFERENCE):
            self.assertTrue(resolve_path(path).is_file(), path)
        zones, meta = load_zones(resolve_path(cfg.zones_path))
        self.assertTrue(zones)
        self.assertIsNotNone(read_image(resolve_path(meta["reference_image"])))

    def test_paths_written_in_the_docs_exist(self) -> None:
        """Every repo path in backticks, links or commands of the documents has to be real."""
        created_later = ("data/logs", "runs/", "data/mta_yolo_synth", "configs/local_config.yaml",
                         "configs/custom_zones.json", "data/reference_custom.png", "models/mta_best_old.pt",
                         "data/feedback_captures", "models/mta_classifier_old.pt", "models/mta_best.onnx", "models/mta_classifier.onnx")
        pattern = re.compile(r"(?<![\w/.\-])((?:src|scripts|configs|data|assets|models|docs|notebooks|tests)/[\w./\-]*[\w/])")
        for doc in [PROJECT_ROOT / "README.md", *sorted((PROJECT_ROOT / "docs").glob("*.md"))]:
            for path in sorted(set(pattern.findall(doc.read_text(encoding="utf-8")))):
                if not path.startswith(created_later):
                    self.assertTrue((PROJECT_ROOT / path).exists(), f"{doc.name}: {path}")


if __name__ == "__main__":
    unittest.main()
