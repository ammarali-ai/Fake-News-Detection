"""Download the three public datasets into ./data (about 250 MB, mostly WELFake)."""
import hashlib
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
FILES = {
    "WELFake_Dataset.csv": "https://zenodo.org/records/4561253/files/WELFake_Dataset.csv?download=1",
    "urdu_train.parquet": "https://huggingface.co/datasets/community-datasets/urdu_fake_news/resolve/main/data/train-00000-of-00001.parquet",
    "urdu_test.parquet": "https://huggingface.co/datasets/community-datasets/urdu_fake_news/resolve/main/data/test-00000-of-00001.parquet",
    "spanish_fakedes.csv": "https://huggingface.co/datasets/mariagrandury/fake_news_corpus_spanish/resolve/main/test.csv",
}

SHA256 = {
    "WELFake_Dataset.csv": "665331424230fc452e9482c3547a6a199a2c29745ade8d236950d1d105223773",
    "urdu_train.parquet": "b1fdfb8d0f06873f64d42a9ad1db896daf9e41a431b8176019c19df6316acb19",
    "urdu_test.parquet": "2337bbb1161129674e3dbd1a48888c4402c512c77356c643d32d92dcdd2f20ba",
    "spanish_fakedes.csv": "1f2ea83364ff1b2eb6af4f6ad1e9f0996d9537b0ba21b8648180a4a4d3307983",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, url in FILES.items():
        dest = DATA / name
        if dest.exists():
            print("already have", name)
            continue
        print("downloading", name, "...")
        urllib.request.urlretrieve(url, dest)
    for name in FILES:
        ok = sha256(DATA / name) == SHA256[name]
        print(f"{name}: {'hash OK' if ok else 'HASH MISMATCH - the file differs from the one used in the report'}")
    print("done")
