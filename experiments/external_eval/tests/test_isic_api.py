import unittest
from urllib.parse import parse_qs, urlsplit

from experiments.external_eval.isic_api import list_ham10000_records


_BASE_URL = "https://api.isic-archive.com/api/v2/images/search/"
_NEXT_URL = (
    "https://api.isic-archive.com/api/v2/images/search/"
    "?collections=212&cursor=page-two&limit=2"
)


def _image_record(image_id, lesion_id):
    return {
        "public": True,
        "isic_id": image_id,
        "copyright_license": "CC-BY-NC",
        "attribution": "MILK study team",
        "files": {
            "full": {
                "url": f"https://isic-archive.s3.us-east-1.amazonaws.com/images/{image_id}.jpg",
                "size": 22038,
            },
            "thumbnail_256": {
                "url": f"https://isic-archive.s3.us-east-1.amazonaws.com/thumbnails/{image_id}.jpg",
                "size": 4923,
            },
        },
        "metadata": {
            "acquisition": {
                "pixels_x": 600,
                "pixels_y": 450,
                "image_type": "dermoscopic",
            },
            "clinical": {
                "diagnosis_3": "Nevus",
                "lesion_id": lesion_id,
            },
        },
    }


class FixtureFetcher:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        if url not in self.pages:
            raise AssertionError(f"unexpected URL: {url}")
        return self.pages[url]


def _two_page_fixture():
    initial_url = f"{_BASE_URL}?collections=212&limit=2"
    pages = {
        initial_url: {
            "count": 3,
            "next": _NEXT_URL,
            "previous": None,
            "results": [
                _image_record("ISIC_0024306", "IL_7252831"),
                _image_record("ISIC_0024307", "IL_7252832"),
            ],
        },
        _NEXT_URL: {
            "count": None,
            "next": None,
            "previous": initial_url,
            "results": [_image_record("ISIC_0024308", "IL_7252833")],
        },
    }
    return initial_url, pages


class IsicCollectionListingTests(unittest.TestCase):
    def test_follows_collection_pages_and_preserves_source_metadata(self):
        initial_url, pages = _two_page_fixture()
        fetcher = FixtureFetcher(pages)

        records = list_ham10000_records(fetcher, page_size=2)

        self.assertEqual(
            [record["isic_id"] for record in records],
            ["ISIC_0024306", "ISIC_0024307", "ISIC_0024308"],
        )
        self.assertEqual(fetcher.calls, [initial_url, _NEXT_URL])
        self.assertEqual(
            parse_qs(urlsplit(fetcher.calls[0]).query),
            {"collections": ["212"], "limit": ["2"]},
        )
        self.assertEqual(records[0]["copyright_license"], "CC-BY-NC")
        self.assertEqual(records[0]["attribution"], "MILK study team")
        self.assertEqual(records[0]["metadata"]["clinical"]["diagnosis_3"], "Nevus")
        self.assertEqual(
            records[0]["metadata"]["clinical"]["lesion_id"], "IL_7252831"
        )

    def test_returns_empty_list_for_empty_collection(self):
        initial_url = f"{_BASE_URL}?collections=212&limit=100"
        fetcher = FixtureFetcher(
            {
                initial_url: {
                    "count": 0,
                    "next": None,
                    "previous": None,
                    "results": [],
                }
            }
        )

        self.assertEqual(list_ham10000_records(fetcher), [])
        self.assertEqual(fetcher.calls, [initial_url])

    def test_rejects_final_record_count_short_of_first_page_count(self):
        initial_url = f"{_BASE_URL}?collections=212&limit=100"
        fetcher = FixtureFetcher(
            {
                initial_url: {
                    "count": 2,
                    "next": None,
                    "previous": None,
                    "results": [_image_record("ISIC_0024306", "IL_7252831")],
                }
            }
        )

        with self.assertRaisesRegex(ValueError, "expected 2 records"):
            list_ham10000_records(fetcher)

    def test_rejects_a_pagination_cycle(self):
        initial_url = f"{_BASE_URL}?collections=212&limit=100"
        fetcher = FixtureFetcher(
            {
                initial_url: {
                    "count": 1,
                    "next": initial_url,
                    "previous": None,
                    "results": [_image_record("ISIC_0024306", "IL_7252831")],
                }
            }
        )

        with self.assertRaisesRegex(ValueError, "pagination cycle"):
            list_ham10000_records(fetcher)
        self.assertEqual(fetcher.calls, [initial_url])

    def test_rejects_next_link_outside_the_official_api(self):
        initial_url = f"{_BASE_URL}?collections=212&limit=100"
        fetcher = FixtureFetcher(
            {
                initial_url: {
                    "count": 1,
                    "next": "https://example.com/next",
                    "previous": None,
                    "results": [_image_record("ISIC_0024306", "IL_7252831")],
                }
            }
        )

        with self.assertRaisesRegex(ValueError, "official ISIC API"):
            list_ham10000_records(fetcher)
        self.assertEqual(fetcher.calls, [initial_url])

    def test_rejects_duplicate_image_ids_across_pages(self):
        initial_url = f"{_BASE_URL}?collections=212&limit=2"
        pages = {
            initial_url: {
                "count": 2,
                "next": _NEXT_URL,
                "previous": None,
                "results": [_image_record("ISIC_0024306", "IL_7252831")],
            },
            _NEXT_URL: {
                "count": None,
                "next": None,
                "previous": initial_url,
                "results": [_image_record("ISIC_0024306", "IL_7252831")],
            },
        }

        with self.assertRaisesRegex(ValueError, "duplicate ISIC ID"):
            list_ham10000_records(FixtureFetcher(pages), page_size=2)

    def test_rejects_a_contradictory_later_page_count(self):
        initial_url, pages = _two_page_fixture()
        pages[_NEXT_URL]["count"] = 4

        with self.assertRaisesRegex(ValueError, "count changed"):
            list_ham10000_records(FixtureFetcher(pages), page_size=2)

    def test_rejects_malformed_image_records(self):
        initial_url = f"{_BASE_URL}?collections=212&limit=100"
        invalid_record = _image_record("ISIC_0024306", "IL_7252831")
        del invalid_record["files"]["full"]["url"]
        fetcher = FixtureFetcher(
            {
                initial_url: {
                    "count": 1,
                    "next": None,
                    "previous": None,
                    "results": [invalid_record],
                }
            }
        )

        with self.assertRaisesRegex(ValueError, "full image URL"):
            list_ham10000_records(fetcher)

    def test_surfaces_fetch_errors(self):
        def fail_fetch(url):
            raise OSError("network unavailable")

        with self.assertRaisesRegex(OSError, "network unavailable"):
            list_ham10000_records(fail_fetch)

    def test_rejects_invalid_page_size(self):
        with self.assertRaisesRegex(ValueError, "page_size"):
            list_ham10000_records(lambda _: {}, page_size=0)


if __name__ == "__main__":
    unittest.main()
