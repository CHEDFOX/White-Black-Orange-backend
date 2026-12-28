"""How often does the headline reader get the tone right?

    python -m scripts.test_tone FILE.csv

``FILE.csv`` has ``text`` and ``label`` (0 bad, 1 good, 2 neither), as in the
Twitter Financial News Sentiment set (MIT licence). Use a part the word lists
were not built on; the numbers belong in ``reading.TONE_TEST``.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from app.research.reading import tone


def main(path: str) -> dict[str, float]:
    rows = pd.read_csv(path)
    label = rows["label"].to_numpy()
    said = np.array([1 if t > 0 else 0 if t < 0 else 2 for t in map(tone, rows["text"])])
    both = (said != 2) & (label != 2)
    return {
        "headlines": len(rows),
        "right": round(float((said == label).mean()), 3),
        "right_if_always_neutral": round(float((label == 2).mean()), 3),
        "good_is_good": round(float((label[said == 1] == 1).mean()), 3),
        "bad_is_bad": round(float((label[said == 0] == 0).mean()), 3),
        "side_right": round(float((said[both] == label[both]).mean()), 3),
    }


if __name__ == "__main__":
    print(main(sys.argv[1]))
