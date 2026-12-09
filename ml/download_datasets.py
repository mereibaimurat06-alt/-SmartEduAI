import argparse
import hashlib
import json
import re
import shutil
import struct
import zipfile
import zlib
from pathlib import Path
from urllib.request import Request, urlopen

SOURCES = {
    "ednet": "https://github.com/riiid/ednet",
    "assistments": "https://sites.google.com/site/assistmentsdata/",
    "junyi": "https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=1198",
    "sciq": "https://huggingface.co/datasets/allenai/sciq",
    "mmlu": "https://huggingface.co/datasets/cais/mmlu",
}

DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
DOWNLOADS = {
    "kt1.zip": DRIVE.format("1AmGcOs5U31wIIqvthn9ARqJMrMTFTcaw"),
    "contents.zip": DRIVE.format("117aYJAWG3GU48suS66NPaB82HwFj6xWS"),
}
ASSISTMENTS = DRIVE.format("1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE")
LOCAL_HEADER = struct.Struct("<4s5H3I2H")


def download(url, target, archive=True):
    if target.exists():
        return
    partial = target.with_suffix(".partial")
    with urlopen(url, timeout=60) as response, partial.open("wb") as stream:
        if archive:
            signature = response.read(4)
            if signature != b"PK\x03\x04":
                raise ValueError("Expected a ZIP archive. Follow the manual instructions in README.")
            stream.write(signature)
        shutil.copyfileobj(response, stream, length=1024 * 1024)
    if archive and not zipfile.is_zipfile(partial):
        raise ValueError(f"Incomplete archive: {target.name}")
    partial.replace(target)


def ednet_prefix(root, students):
    """Repack the first N complete student files, without retrieving the entire KT1 archive."""
    target = root / "kt1-prefix.zip"
    if target.exists():
        raise FileExistsError(f"Move the existing {target.name} before writing a new sample.")
    # The public KT1 archive uses local headers with known, non-ZIP64 compressed lengths.
    # Range responses are validated so that a non-range endpoint cannot allocate a full archive.
    url = DOWNLOADS["kt1.zip"] + "&smartedu=prefix"
    byte_count = 16 * 1024 * 1024
    with urlopen(Request(url, headers={"Range": f"bytes=0-{byte_count - 1}"}), timeout=90) as response:
        expected = re.fullmatch(r"bytes 0-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status != 206 or not expected or int(expected[1]) + 1 != byte_count:
            raise ValueError("The server did not return the requested KT1 prefix.")
        data = response.read(byte_count)
    cursor, entries = 0, 0
    partial = target.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        while entries < students and cursor + LOCAL_HEADER.size <= len(data):
            signature, _, flags, method, _, _, checksum, compressed, size, names, extra = LOCAL_HEADER.unpack_from(data, cursor)
            if signature != b"PK\x03\x04" or flags & 9 or compressed == 0xFFFFFFFF:
                raise ValueError("Unexpected local ZIP header in KT1.")
            start = cursor + LOCAL_HEADER.size + names + extra
            name = data[cursor + LOCAL_HEADER.size:cursor + LOCAL_HEADER.size + names].decode("ascii")
            cursor = start + compressed
            if cursor > len(data):
                break
            if not re.fullmatch(r"KT1/u\d+\.csv", name):
                continue
            blob = data[start:cursor]
            if method == 8:
                content = zlib.decompress(blob, -15)
            elif method == 0:
                content = blob
            else:
                raise ValueError(f"Unsupported KT1 compression: {method}")
            if len(content) != size or zlib.crc32(content) != checksum:
                raise ValueError(f"ZIP checksum failed: {name}")
            archive.writestr(name, content)
            entries += 1
    if entries != students:
        raise ValueError(f"Prefix contained only {entries} complete student files.")
    partial.replace(target)
    provenance = {"dataset": "EdNet-KT1", "source": SOURCES["ednet"], "original_size": int(expected[2]),
                  "selection": "first complete student files in public archive order",
                  "students": entries, "prefix_sha256": hashlib.sha256(data).hexdigest(),
                  "range": f"bytes=0-{byte_count - 1}"}
    (root / "kt1-prefix-provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--download", action="store_true", help="Download after reviewing the provider's conditions")
    parser.add_argument("--ednet-prefix-students", type=int, choices=range(7, 5001), metavar="7..5000",
                        help="Download a convenience sample of the first N KT1 student files")
    args = parser.parse_args()
    root = args.root / args.source
    root.mkdir(parents=True, exist_ok=True)
    print(f"{SOURCES[args.source]} -> {root}", flush=True)
    if args.ednet_prefix_students:
        if args.source != "ednet" or not args.download:
            parser.error("--ednet-prefix-students requires ednet --download")
        if (root / "kt1.zip").exists():
            parser.error("Use the existing full KT1 archive or a separate --root for the prefix sample.")
        download(DOWNLOADS["contents.zip"], root / "contents.zip")
        print(json.dumps(ednet_prefix(root, args.ednet_prefix_students), indent=2))
    elif args.download and args.source == "ednet":
        if (root / "kt1-prefix.zip").exists():
            parser.error("Use a separate --root for the full archive to keep selections separate.")
        for filename, url in DOWNLOADS.items():
            download(url, root / filename)
    elif args.download and args.source == "assistments":
        download(ASSISTMENTS, root / "skill_builder_corrected.csv", archive=False)


if __name__ == "__main__":
    main()