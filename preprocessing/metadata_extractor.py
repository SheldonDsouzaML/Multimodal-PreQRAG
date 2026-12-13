# preprocessing/metadata_extractor.py

from collections import Counter
import re


class MetadataExtractor:

    @staticmethod
    def extract_metadata(chunk):

        text = chunk["content"]

        words = re.findall(
            r"\b[a-zA-Z]{4,}\b",
            text.lower()
        )

        common_words = Counter(words)

        keywords = [
            word
            for word, count
            in common_words.most_common(10)
        ]

        return {
            "source": chunk["source"],
            "type": chunk["type"],
            "word_count": len(words),
            "keywords": keywords
        }