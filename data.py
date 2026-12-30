"""Download the public movie review dataset (2,000 reviews, half positive)."""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/movie_reviews.zip"
FOLDER = Path(__file__).parent / "data"


def load() -> tuple[list[str], list[int]]:
    """Return the reviews and their labels: 1 is positive, 0 is negative."""
    root = FOLDER / "movie_reviews"
    if not root.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(FOLDER)
    texts, labels = [], []
    for name, label in (("neg", 0), ("pos", 1)):
        for path in sorted((root / name).glob("*.txt")):
            texts.append(path.read_text(encoding="utf-8", errors="replace"))
            labels.append(label)
    return texts, labels
