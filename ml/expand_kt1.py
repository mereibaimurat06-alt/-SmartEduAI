"""Recover CRC-verified student files from a locally saved official KT1 prefix."""
import argparse
import shutil
import zipfile
import zlib
from pathlib import Path

from ml.download_datasets import LOCAL_HEADER


def expand(prefix, contents, output, count):
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(contents, output / "contents.zip")
    target = output / "kt1.zip"
    temporary = output / "kt1.incomplete"
    with prefix.open("rb") as stream, zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        actual = 0
        while actual < count:
            header = stream.read(LOCAL_HEADER.size)
            if len(header) != LOCAL_HEADER.size:
                break
            signature, _, flags, method, _, _, crc, compressed, size, names, extra = LOCAL_HEADER.unpack(header)
            if signature != b"PK\x03\x04" or flags & 9 or compressed > 50_000_000:
                raise ValueError("Unexpected KT1 ZIP header.")
            name = stream.read(names).decode("ascii")
            stream.read(extra)
            data = stream.read(compressed)
            if len(data) != compressed:
                break
            if not name.startswith("KT1/u") or not name.endswith(".csv"):
                continue
            if method not in (0, 8):
                raise ValueError(f"Unexpected compression method: {method}")
            content = zlib.decompress(data, -15) if method == 8 else data
            if len(content) != size or zlib.crc32(content) != crc:
                raise ValueError(f"Invalid ZIP entry: {name}")
            archive.writestr(name, content)
            actual += 1
    if actual != count:
        raise ValueError(f"Only {actual} complete student files available.")
    temporary.replace(target)
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix", type=Path)
    parser.add_argument("contents", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--students", type=int, default=5100)
    args = parser.parse_args()
    print(expand(args.prefix, args.contents, args.output, args.students))