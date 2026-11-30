import unittest

from experiments.external_eval.ddi_access import assess_ddi_access


_OFFICIAL_PAGES = [
    "https://ddi-dataset.github.io/",
    "https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images",
]


class DdiAccessTests(unittest.TestCase):
    def test_registration_required_access_is_recorded_without_download_permission(self):
        status = assess_ddi_access(_OFFICIAL_PAGES, "registration_required")

        self.assertEqual(status["status"], "registration_required")
        self.assertFalse(status["download_permitted"])
        self.assertFalse(status["images_acquired"])
        self.assertEqual(status["image_count"], 656)
        self.assertEqual(status["unique_patient_count"], 570)
        self.assertEqual(status["skin_tone_counts"], {"FST I-II": 208, "FST III-IV": 241, "FST V-VI": 207})
        self.assertEqual(status["official_pages"], _OFFICIAL_PAGES)

    def test_rejects_an_unrecognized_access_state(self):
        with self.assertRaisesRegex(ValueError, "observed_access"):
            assess_ddi_access(_OFFICIAL_PAGES, "unrestricted")


if __name__ == "__main__":
    unittest.main()
