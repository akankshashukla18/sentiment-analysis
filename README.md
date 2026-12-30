# 🎬 Review Sentiment Analyzer

Tells you whether a movie review is positive or negative, and shows the words that decided it.

My first version used Naive Bayes on single words. This one compares it with two stronger models on the same data and picks the winner by cross-validation, not by the test score.

## Results

Trained on 1,600 reviews and tested on 400 it had never seen.

| Model | Cross-validation accuracy | Test accuracy | Test F1 |
| --- | --- | --- | --- |
| Naive Bayes (first version) | 81.7% | 80.5% | 0.801 |
| Logistic regression | 85.9% | 85.5% | 0.856 |
| **Linear SVM (chosen)** | **87.6%** | **87.3%** | **0.874** |

What the chosen model got right and wrong on the 400 test reviews:

| | Said negative | Said positive |
| --- | --- | --- |
| Really negative | 172 | 28 |
| Really positive | 23 | 177 |

`compare_llm.py` scores Gemini on the same test reviews. It needs an API key, and I haven't published a result yet.

## Run it

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

The first run downloads the dataset (4 MB).

## Limits

- The reviews are from the early 2000s and in English only.
- Sarcasm and mixed reviews are hard for a model that counts words and word pairs.

## Credits

Data: the polarity dataset v2.0 by Bo Pang and Lillian Lee (ACL 2004), distributed with NLTK. Written with AI assistance (Claude).
