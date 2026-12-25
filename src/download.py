"""Download the PhysioNet/CinC Challenge 2019 training files from the public bucket."""

import hashlib
import http.client
import threading
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "physionet-open.s3.amazonaws.com"
BUCKET = f"https://{HOST}/"
PREFIX = "challenge-2019/1.0.0/training/"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
LOCAL = threading.local()  # one reused connection per worker
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_objects(prefix):
    token, found = None, []
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        url = BUCKET + "?" + urllib.parse.urlencode(query)
        with urllib.request.urlopen(url, timeout=60) as response:
            root = ET.fromstring(response.read())
        for item in root.findall("s:Contents", NS):
            key = item.find("s:Key", NS).text
            if key.endswith(".psv"):
                found.append((key, item.find("s:ETag", NS).text.strip('"')))
        nxt = root.find("s:NextContinuationToken", NS)
        if nxt is None:
            return found
        token = nxt.text


def fetch(item):
    key, etag = item
    target = RAW / key.removeprefix(PREFIX)
    if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == etag:
        return
    for attempt in range(5):
        try:
            if getattr(LOCAL, "connection", None) is None:
                LOCAL.connection = http.client.HTTPSConnection(HOST, timeout=60)
            LOCAL.connection.request("GET", "/" + key)
            response = LOCAL.connection.getresponse()
            body = response.read()
            if response.status != 200:
                raise OSError(f"HTTP {response.status} for {key}")
            break
        except (OSError, http.client.HTTPException):
            LOCAL.connection = None
            if attempt == 4:
                raise
    if hashlib.md5(body).hexdigest() != etag:
        raise ValueError(f"checksum mismatch: {key}")
    target.write_bytes(body)


def main():
    for name in ("training_setA", "training_setB"):
        (RAW / name).mkdir(parents=True, exist_ok=True)
        objects = list_objects(PREFIX + name + "/")
        with ThreadPoolExecutor(48) as pool:
            list(pool.map(fetch, objects))
        print(name, len(objects), "files verified", flush=True)


if __name__ == "__main__":
    main()
