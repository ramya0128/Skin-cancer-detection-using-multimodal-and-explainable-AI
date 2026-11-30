import unittest

from experiments.external_eval.compatibility import build_label_mapping


_PAD_CLASSES = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")


class HamLabelCompatibilityTests(unittest.TestCase):
    def test_only_explicit_exact_diagnoses_map_to_pad_classes(self):
        labels = [
            "Basal cell carcinoma",
            "Melanoma, NOS",
            "Nevus",
            "Solar or actinic keratosis",
            "Pigmented benign keratosis",
            "Squamous cell carcinoma, NOS",
            "Dermatofibroma",
            "Unrecognized",
        ]

        mapping = build_label_mapping(labels, _PAD_CLASSES)
        by_source = {row["source_label"]: row for row in mapping}

        self.assertEqual(by_source["Basal cell carcinoma"]["target_class"], "BCC")
        self.assertEqual(by_source["Melanoma, NOS"]["target_class"], "MEL")
        self.assertEqual(by_source["Nevus"]["target_class"], "NEV")
        for label in labels[3:]:
            self.assertEqual(by_source[label]["target_class"], "")
            self.assertEqual(by_source[label]["decision"], "unmapped")

    def test_does_not_map_to_a_pad_class_absent_from_model_outputs(self):
        mapping = build_label_mapping(["Nevus"], ("BCC", "MEL"))

        self.assertEqual(mapping[0]["target_class"], "")
        self.assertEqual(mapping[0]["decision"], "unmapped")

    def test_rejects_empty_or_invalid_target_classes(self):
        with self.assertRaisesRegex(ValueError, "target_classes"):
            build_label_mapping(["Nevus"], ())


if __name__ == "__main__":
    unittest.main()
