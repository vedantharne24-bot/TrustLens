"""Run with: python -m unittest test_app"""
import csv
import random
import socket
import unittest
from unittest.mock import Mock, patch

import app as trustlens
import safe_fetch


def address(ip):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]


class Pages(unittest.TestCase):
    def setUp(self):
        self.client = trustlens.app.test_client()

    def test_page_and_its_files_load(self):
        for path in ("/", "/static/style.css", "/static/script.js"):
            with self.client.get(path) as response:
                self.assertEqual(response.status_code, 200, path)

    def test_text_review(self):
        body = self.client.post("/predict", json={"text": "Love this! Well made and very comfortable."}).json
        self.assertIn(body["results"][0]["prediction"], ("Fake", "Real"))

    def test_empty_input(self):
        self.assertEqual(self.client.post("/predict", json={"text": " "}).status_code, 400)

    def test_predictions_match_the_labels(self):
        with open("fake_reviews_dataset.csv", encoding="utf8") as file:
            rows = random.Random(1).sample(list(csv.DictReader(file)), 1000)
        guesses = trustlens.model.predict([trustlens.clean_text(row["text_"]) for row in rows])
        right = sum(guess == (row["label"] == "CG") for guess, row in zip(guesses, rows))
        self.assertGreater(right, 800)


class Links(unittest.TestCase):
    def test_private_addresses_are_refused(self):
        for ip in ("127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254"):
            with patch.object(safe_fetch.socket, "getaddrinfo", return_value=address(ip)), \
                    patch.object(safe_fetch.requests, "get") as get:
                with self.assertRaises(ValueError):
                    safe_fetch.fetch("http://example.com/")
                get.assert_not_called()

    def test_redirect_to_a_private_address_is_refused(self):
        moved = Mock(is_redirect=True, headers={"Location": "http://internal/"})
        with patch.object(safe_fetch.socket, "getaddrinfo", side_effect=[address("93.184.216.34"), address("10.0.0.5")]), \
                patch.object(safe_fetch.requests, "get", return_value=moved) as get:
            with self.assertRaises(ValueError):
                safe_fetch.fetch("https://example.com/")
        self.assertEqual(get.call_count, 1)

    def test_other_link_types_are_refused(self):
        for url in ("file:///etc/passwd", "ftp://example.com", "example.com"):
            with self.assertRaises(ValueError):
                safe_fetch.fetch(url)


if __name__ == "__main__":
    unittest.main()
