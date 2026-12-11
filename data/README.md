# Data

The datasets are not stored in this repository. Download them with:

    python scripts/download_data.py

| File | Dataset | Language | Size | Licence | Source |
|---|---|---|---|---|---|
| WELFake_Dataset.csv | WELFake (Verma et al., 2021) | English | 72,134 articles (61,924 after cleaning) | CC BY 4.0 | https://doi.org/10.5281/zenodo.4561253 |
| urdu_train.parquet, urdu_test.parquet | Bend the Truth (Amjad et al., 2020) | Urdu | 900 articles (638 / 262) | No formal licence; the authors' README says it can be used for free with citation | https://huggingface.co/datasets/community-datasets/urdu_fake_news (original: https://github.com/MaazAmjad/Datasets-for-Urdu-news) |
| spanish_fakedes.csv | Spanish Fake News Corpus, FakeDeS @ IberLEF 2021 (Posadas-Durán et al., 2019; Gómez-Adorno et al., 2021) | Spanish | 572 articles | CC BY 4.0 (per the mirror) | https://huggingface.co/datasets/mariagrandury/fake_news_corpus_spanish |

Important note on WELFake labels: the Zenodo page says 0 = fake and 1 = real, but the file itself
has the opposite. 21,266 rows labelled 0 contain a "(Reuters)" dateline against 16 rows labelled 1,
and all New York Times articles are labelled 0. This project therefore uses 1 = fake, 0 = real.
