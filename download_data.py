"""Download Fashion-MNIST and verify each file against the publisher's MD5."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from shutil import copyfileobj

from experiment import HASHES, ROOT

BASE = "https://fashion-mnist.s3.eu-central-1.amazonaws.com/"
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]


def prepare(directory):
    directory.mkdir(exist_ok=True)
    for name, expected in zip(FILES, HASHES, strict=True):
        path = directory / name
        if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == expected:
            print("Verified", name)
            continue
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with urlopen(BASE + name, timeout=120) as response, partial.open("wb") as output:
                copyfileobj(response, output)
            if hashlib.md5(partial.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")
            partial.replace(path)
            print("Downloaded and verified", name)
        finally:
            partial.unlink(missing_ok=True)


if __name__ == "__main__":
    prepare(ROOT / "dataset")
