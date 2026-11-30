import csv
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

from PIL import Image

from experiments.external_eval.acquire import download_ham10000


_IMAGE_URL = "https://isic-archive.s3.us-east-1.amazonaws.com/images/ISIC_0024306.jpg"


def _jpeg_bytes():
    image = Image.new("RGB", (12, 8), color=(80, 120, 160))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def _record(image_id="ISIC_0024306", payload=None):
    payload = _jpeg_bytes() if payload is None else payload
    return {
        "public": True,
        "isic_id": image_id,
        "copyright_license": "CC-BY-NC",
        "attribution": "MILK study team",
        "files": {
            "full": {
                "url": _IMAGE_URL.replace("ISIC_0024306", image_id),
                "size": len(payload),
            }
        },
        "metadata": {
            "acquisition": {"image_type": "dermoscopic"},
            "clinical": {
                "diagnosis_1": "Benign",
                "diagnosis_2": "Benign melanocytic proliferations",
                "diagnosis_3": "Nevus",
                "lesion_id": "IL_7252831",
            },
        },
    }


class _Response(io.BytesIO):
    def __init__(self, content, status=200, headers=None):
        super().__init__(content)
        self.status = status
        self.headers = headers or {}

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class _FixtureOpener:
    def __init__(self, payloads):
        self.payloads = payloads
        self.ranges = []

    def __call__(self, request):
        self.assert_request(request)
        url = request.full_url
        payload = self.payloads[url]
        if request.get_method() == "HEAD":
            return _Response(
                b"",
                headers={"Content-Length": str(len(payload))},
            )
        range_header = request.get_header("Range")
        self.ranges.append(range_header)
        if range_header:
            offset = int(range_header.removeprefix("bytes=").removesuffix("-"))
            if offset >= len(payload):
                raise HTTPError(
                    url,
                    416,
                    "Range Not Satisfiable",
                    {},
                    None,
                )
            return _Response(
                payload[offset:],
                status=206,
                headers={
                    "Content-Length": str(len(payload) - offset),
                    "Content-Range": f"bytes {offset}-{len(payload) - 1}/{len(payload)}",
                },
            )
        return _Response(payload, headers={"Content-Length": str(len(payload))})

    @staticmethod
    def assert_request(request):
        if not isinstance(request, Request):
            raise AssertionError("opener must receive a urllib Request")


class HamAcquisitionTests(unittest.TestCase):
    def test_downloads_original_bytes_and_writes_provenance_manifest(self):
        payload = _jpeg_bytes()
        record = _record(payload=payload)
        opener = _FixtureOpener({_IMAGE_URL: payload})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = download_ham10000([record], root, opener)

            image_path = root / "original" / "ISIC_0024306.jpg"
            self.assertEqual(image_path.read_bytes(), payload)
            self.assertEqual(opener.ranges, [None])
            with manifest_path.open(encoding="utf-8", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["image_id"], "ISIC_0024306")
            self.assertEqual(row["ground_truth_label"], "Nevus")
            self.assertEqual(row["lesion_id"], "IL_7252831")
            self.assertEqual(row["patient_id"], "")
            self.assertEqual(row["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(row["source_advertised_byte_count"], str(len(payload)))
            self.assertEqual(row["byte_count"], str(len(payload)))
            self.assertEqual(row["size_matches_source_metadata"], "true")
            self.assertEqual(row["dataset_source"], "ISIC collection 212")
            self.assertEqual(row["license"], "CC-BY-NC")
            self.assertEqual(row["attribution"], "MILK study team")
            self.assertEqual(row["width"], "12")
            self.assertEqual(row["height"], "8")
            self.assertEqual(row["format"], "JPEG")

    def test_resumes_a_partial_download_using_http_range(self):
        payload = _jpeg_bytes()
        record = _record(payload=payload)
        offset = len(payload) // 2
        opener = _FixtureOpener({_IMAGE_URL: payload})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original"
            original.mkdir()
            (original / "ISIC_0024306.jpg.part").write_bytes(payload[:offset])

            download_ham10000([record], root, opener)

            self.assertEqual(opener.ranges, [f"bytes={offset}-"])
            self.assertEqual((original / "ISIC_0024306.jpg").read_bytes(), payload)
            self.assertFalse((original / "ISIC_0024306.jpg.part").exists())

    def test_promotes_a_complete_partial_file_after_http_range_416(self):
        payload = _jpeg_bytes()
        record = _record(payload=payload)
        opener = _FixtureOpener({_IMAGE_URL: payload})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original"
            original.mkdir()
            (original / "ISIC_0024306.jpg.part").write_bytes(payload)

            download_ham10000([record], root, opener)

            self.assertEqual(opener.ranges, [f"bytes={len(payload)}-"])
            self.assertEqual((original / "ISIC_0024306.jpg").read_bytes(), payload)
            self.assertFalse((original / "ISIC_0024306.jpg.part").exists())

    def test_records_mismatch_between_api_size_and_verified_download(self):
        payload = _jpeg_bytes()
        record = _record(payload=payload)
        record["files"]["full"]["size"] += 1

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = download_ham10000(
                [record], root, _FixtureOpener({_IMAGE_URL: payload})
            )
            with manifest_path.open(encoding="utf-8", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["source_advertised_byte_count"], str(len(payload) + 1))
            self.assertEqual(row["byte_count"], str(len(payload)))
            self.assertEqual(row["size_matches_source_metadata"], "false")
            self.assertEqual(
                (root / "original" / "ISIC_0024306.jpg").read_bytes(),
                payload,
            )

    def test_rejects_unreadable_image_payload(self):
        payload = b"not an image"
        record = _record(payload=payload)

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "unreadable image"):
                download_ham10000(
                    [record],
                    Path(directory),
                    _FixtureOpener({_IMAGE_URL: payload}),
                )

    def test_preserves_missing_patient_and_lesion_identifiers_as_blank(self):
        payload = _jpeg_bytes()
        record = _record(payload=payload)
        record["metadata"]["clinical"].pop("lesion_id")
        opener = _FixtureOpener({_IMAGE_URL: payload})

        with tempfile.TemporaryDirectory() as directory:
            manifest_path = download_ham10000([record], Path(directory), opener)
            with manifest_path.open(encoding="utf-8", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["lesion_id"], "")
            self.assertEqual(row["patient_id"], "")
            self.assertEqual(row["ground_truth_label"], "Nevus")

    def test_rejects_duplicate_ids_and_unsafe_ids(self):
        payload = _jpeg_bytes()
        record = _record(payload=payload)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "duplicate ISIC ID"):
                download_ham10000(
                    [record, record],
                    Path(directory),
                    _FixtureOpener({_IMAGE_URL: payload}),
                )

        unsafe = _record(image_id="../outside", payload=payload)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "unsafe ISIC ID"):
                download_ham10000(
                    [unsafe],
                    Path(directory),
                    _FixtureOpener({unsafe["files"]["full"]["url"]: payload}),
                )


if __name__ == "__main__":
    unittest.main()
