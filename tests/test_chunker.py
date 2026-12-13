import unittest

from preprocessing.chunker import DocumentChunker


class DocumentChunkerTests(unittest.TestCase):
    def test_short_text_is_preserved(self):
        chunker = DocumentChunker(chunk_size=100, chunk_overlap=10)
        result = chunker.chunk_document({
            "source": "notes.txt",
            "type": "text",
            "content": "A short document.",
        })
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["content"], "A short document.")
        self.assertEqual(result[0]["source"], "notes.txt")

    def test_long_text_chunks_respect_maximum_length(self):
        chunker = DocumentChunker(chunk_size=80, chunk_overlap=12)
        text = " ".join([f"Sentence number {i} contains useful information." for i in range(20)])
        chunks = chunker._split_text(text)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 80 for chunk in chunks))

    def test_page_metadata_is_preserved(self):
        chunker = DocumentChunker(chunk_size=100, chunk_overlap=10)
        result = chunker.chunk_document({
            "source": "manual.pdf",
            "type": "pdf",
            "pages": [
                {"page": 4, "content": "First page content."},
                {"page": 5, "content": "Second page content."},
            ],
        })
        self.assertEqual([item["page"] for item in result], [4, 5])

    def test_invalid_chunk_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            DocumentChunker(chunk_size=10, chunk_overlap=10)
        with self.assertRaises(ValueError):
            DocumentChunker(chunk_size=0, chunk_overlap=0)


if __name__ == "__main__":
    unittest.main()
