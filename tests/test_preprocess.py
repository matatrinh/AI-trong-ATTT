import unittest

from web_attack_cnn_demo.preprocess import BowImageVectorizer, extract_url_and_payload, split_raw_requests, tokenize_request


RAW = """GET http://localhost:8080/tienda1/index.jsp HTTP/1.1
User-Agent: Test
Connection: close


POST http://localhost:8080/tienda1/publico/anadir.jsp HTTP/1.1
Content-Length: 17

id=1&name=test
"""


class PreprocessTests(unittest.TestCase):
    def test_split_raw_requests(self):
        requests = split_raw_requests(RAW)
        self.assertEqual(len(requests), 2)
        self.assertTrue(requests[0].startswith("GET "))
        self.assertTrue(requests[1].startswith("POST "))

    def test_extract_url_and_payload_drops_headers(self):
        selected = extract_url_and_payload(split_raw_requests(RAW)[1])
        self.assertIn("anadir.jsp", selected)
        self.assertIn("id=1", selected)
        self.assertNotIn("Content-Length", selected)

    def test_tokenize_request_marks_sql_like_payload(self):
        tokens = tokenize_request("GET http://x/a.jsp?id=1%20OR%201=1 HTTP/1.1")
        self.assertIn("query_key:id", tokens)
        self.assertIn("marker:or", tokens)

    def test_vectorizer_outputs_image(self):
        requests = split_raw_requests(RAW)
        vectorizer = BowImageVectorizer(vocab_size=128, image_width=16).fit(requests)
        image = vectorizer.transform_one(requests[0])
        self.assertEqual(image.shape, (1, 8, 16))


if __name__ == "__main__":
    unittest.main()

