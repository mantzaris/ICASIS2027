"""Retrieve specific PORTIA v2 ZIP64 members from Zenodo or verified local split parts."""
import io
import re
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from email.utils import parsedate_to_datetime
from pathlib import Path

from .storage import DATA, RUN, digest, file_hash, load, save, save_bytes, selected_ids, seal, verified

BASE = "https://zenodo.org/records/21409381/files/"
PART_MD5 = ("b03598764afd9268a65956e8e084e49e", "d9f271a438ea0d23520539c0d976e565",
            "28b9feda282f0ef733a457b80cc4af10", "01f2871958738c0c5c1010fb39e748fc",
            "3da34043e86f3107e6cf84d4a0f3483e", "9015f29322944473dd5f0eccb31b93b8",
            "49fc13d806f7cc97f82414474939a70e")
PART_NAMES = tuple("PORTIA_audio.z%02d" % number for number in range(1, 7)) + ("PORTIA_audio.zip",)
CACHE = DATA / "audio"
LEDGER = RUN / "acquisition"


class Parts:
    def __init__(self, directory=None):
        self.directory = directory
        self.next_request = 0
        if directory:
            self.sizes = []
            for name, checksum in zip(PART_NAMES, PART_MD5):
                path = Path(directory) / name
                if file_hash(path, "md5") != checksum:
                    raise ValueError(f"Wrong PORTIA v2 part checksum: {name}")
                self.sizes.append(path.stat().st_size)
        else:
            self.sizes = [self.request(disk, 0, 1)[1] for disk in range(len(PART_NAMES))]

    def request(self, disk, offset, length):
        stop = offset + length - 1
        headers = {"Range": f"bytes={offset}-{stop}", "Accept-Encoding": "identity",
                   "User-Agent": "ICASIS-port-acoustics/1.0 (public research)"}
        request = urllib.request.Request(BASE + PART_NAMES[disk] + "?download=1", headers=headers)
        for attempt in range(5):
            time.sleep(max(0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + 0.8
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status != 206 or not match or tuple(map(int, match.groups()[:2])) != (offset, stop):
                        raise ValueError(f"Exact HTTP range unavailable for {PART_NAMES[disk]}. Use --parts-dir.")
                    content = response.read(length + 1)
                    if len(content) != length:
                        raise OSError("Incomplete range")
                    return content, int(match[3])
            except (OSError, urllib.error.HTTPError) as error:
                if attempt == 4 or getattr(error, "code", 0) in (401, 403, 404):
                    raise
                delay = 2 ** attempt
                retry = getattr(error, "headers", {}).get("Retry-After") if getattr(error, "headers", None) else None
                if retry:
                    try:
                        delay = float(retry)
                    except ValueError:
                        delay = max(0, parsedate_to_datetime(retry).timestamp() - time.time())
                self.next_request = max(self.next_request, time.monotonic() + delay)

    def read(self, disk, offset, length):
        if length < 0 or length > 64 * 2**20 or offset < 0:
            raise ValueError("Invalid ZIP range")
        output = bytearray()
        while length:
            if disk >= len(self.sizes):
                raise ValueError("Range exceeds the final disk")
            if offset >= self.sizes[disk]:
                offset -= self.sizes[disk]
                disk += 1
                continue
            count = min(length, self.sizes[disk] - offset)
            if self.directory:
                with (Path(self.directory) / PART_NAMES[disk]).open("rb") as source:
                    source.seek(offset)
                    piece = source.read(count)
            else:
                piece, total = self.request(disk, offset, count)
                if total != self.sizes[disk]:
                    raise ValueError("Remote archive part length changed")
            if len(piece) != count:
                raise ValueError("Short ZIP range")
            output.extend(piece)
            length -= count
            disk, offset = disk + 1, 0
        return bytes(output)


def directory_entries(parts, wanted):
    last = len(parts.sizes) - 1
    tail_size = min(131072, parts.sizes[last])
    tail = parts.read(last, parts.sizes[last] - tail_size, tail_size)
    location = tail.rfind(b"PK\x06\x07")
    if location == -1:
        raise ValueError("Expected a ZIP64 end locator")
    _, end_disk, end_offset, disk_count = struct.unpack_from("<4sIQI", tail, location)
    if disk_count != len(parts.sizes):
        raise ValueError("Wrong number of archive parts")
    end = struct.unpack("<4sQ2H2I4Q", parts.read(end_disk, end_offset, 56))
    if end[0] != b"PK\x06\x06":
        raise ValueError("Invalid ZIP64 end record")
    table = parts.read(end[5], end[9], end[8])
    selected = {}
    stream = io.BytesIO(table)
    for _ in range(end[7]):
        header = struct.unpack("<4s6H3I5H2I", stream.read(46))
        if header[0] != b"PK\x01\x02" or header[3] & 1:
            raise ValueError("Invalid central record")
        name = stream.read(header[10]).decode("utf-8" if header[3] & 2048 else "cp437")
        extra = stream.read(header[11])
        stream.seek(header[12], 1)
        basename = Path(name).name
        if basename not in wanted:
            continue
        if basename in selected:
            raise ValueError(f"Ambiguous release member: {basename}")
        info = zipfile.ZipInfo(name)
        info.file_size, info.compress_size, info.header_offset, info.volume = header[9], header[8], header[16], header[13]
        # ZIP64 disk number follows just those 64-bit sizes/offsets marked as overflowed.
        values = [info.file_size, info.compress_size, info.header_offset, info.volume]
        position = 0
        while position + 4 <= len(extra):
            tag, size = struct.unpack_from("<HH", extra, position)
            raw = io.BytesIO(extra[position + 4:position + 4 + size])
            if tag == 1:
                for idx, value in enumerate(values):
                    limit = 65535 if idx == 3 else 4294967295
                    if value == limit:
                        values[idx] = int.from_bytes(exact(raw, 4 if idx == 3 else 8), "little")
            position += 4 + size
        selected[basename] = dict(zip(("size", "packed", "offset", "disk"), values),
                                  name=name, crc=header[7], method=header[4])
    if stream.tell() != len(table):
        raise ValueError("Directory length mismatch")
    return selected


def exact(stream, count):
    result = stream.read(count)
    if len(result) != count:
        raise ValueError("Short ZIP field")
    return result


def extract(parts, entry):
    if not 0 < entry["size"] <= 4 * 2**20 or not 0 < entry["packed"] <= 5 * 2**20:
        raise ValueError("Unexpected size of three-second recording")
    disk, offset = entry["disk"], entry["offset"]
    # Read one bounded contiguous range per member, including its small local header.
    payload = parts.read(disk, offset, entry["packed"] + 1024)
    header = struct.unpack_from("<4s5H3I2H", payload)
    if header[0] != b"PK\x03\x04" or header[2] & 1 or header[3] != entry["method"]:
        raise ValueError("Central/local ZIP header mismatch")
    start = 30 + header[-2] + header[-1]
    if start > 1024:
        payload = parts.read(disk, offset, entry["packed"] + start)
    encoding = "utf-8" if header[2] & 2048 else "cp437"
    if payload[30:30 + header[-2]].decode(encoding) != entry["name"]:
        raise ValueError("Central/local filename mismatch")
    compressed = payload[start:start + entry["packed"]]
    if entry["method"] == 0:
        return compressed
    if entry["method"] != 8:
        raise ValueError("Unsupported ZIP compression")
    inflater = zlib.decompressobj(-15)
    content = inflater.decompress(compressed, entry["size"] + 1)
    if not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
        raise ValueError("Invalid deflate stream")
    return content


def acquire(args):
    names = selected_ids()
    index_path = LEDGER / "index.json"
    parts = None
    if verified(index_path):
        index = load(index_path)
    else:
        parts = Parts(args.parts_dir)
        index = directory_entries(parts, set(names))
        save(index_path, index)
        seal(index_path)
    records = {}
    for name in names:
        cache = CACHE / name
        record_path = LEDGER / "members" / (name + ".json")
        if record_path.exists():
            previous = load(record_path)
            if previous.get("sha256") and cache.is_file() and file_hash(cache) == previous["sha256"]:
                records[name] = previous
                continue
        entry = index.get(name)
        if entry is None:
            records[name] = {"status": "absent_from_release_directory"}
        else:
            local = Path(args.audio_dir) / name if args.audio_dir else cache
            if local.is_file():
                content = local.read_bytes()
                if len(content) != entry["size"] or zlib.crc32(content) != entry["crc"]:
                    if local == cache:
                        content = None
                    else:
                        raise ValueError(f"Local source differs from the release: {name}")
            else:
                content = None
            if content is None:
                if parts is None:
                    parts = Parts(args.parts_dir)
                content = extract(parts, entry)
            if len(content) != entry["size"] or zlib.crc32(content) != entry["crc"]:
                raise ValueError(f"Release size/CRC mismatch: {name}")
            if not cache.is_file() or file_hash(cache) != digest(content):
                save_bytes(cache, content)
            records[name] = {"status": "verified_bytes", "sha256": digest(content),
                             "bytes": len(content), "crc32": entry["crc"]}
        save(record_path, records[name])
    # Never close the inventory on a transient range/network error.
    save(LEDGER / "inventory.json", records)
    seal(LEDGER / "inventory.json")
    return records
