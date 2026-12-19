"""Retrieve specific PORTIA v2 ZIP64 members from Zenodo or verified local split parts."""
import io
import json
import lzma
import struct
import zipfile
import zlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from .http_ranges import RangeClient, UnsupportedRanges
from .storage import DATA, OUTPUT, RESULTS, RUN, digest, file_hash, load, save, save_bytes, selected_ids, seal, verified

BASE = "https://zenodo.org/records/21409381/files/"
PART_MD5 = ("b03598764afd9268a65956e8e084e49e", "d9f271a438ea0d23520539c0d976e565",
            "28b9feda282f0ef733a457b80cc4af10", "01f2871958738c0c5c1010fb39e748fc",
            "3da34043e86f3107e6cf84d4a0f3483e", "9015f29322944473dd5f0eccb31b93b8",
            "49fc13d806f7cc97f82414474939a70e")
PART_NAMES = tuple("PORTIA_audio.z%02d" % number for number in range(1, 7)) + ("PORTIA_audio.zip",)
CACHE = OUTPUT / "data/audio"
LEDGER = RUN / "acquisition"


class Parts:
    def __init__(self, directory=None):
        self.directory = directory
        self.http = RangeClient()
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
        bodies, total = self.http.fetch(BASE + PART_NAMES[disk] + "?download=1",
                                        [(offset, offset + length - 1)])
        return bodies[offset], total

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


def extract(parts, entry, payload=None):
    if not 0 < entry["size"] <= 4 * 2**20 or not 0 < entry["packed"] <= 5 * 2**20:
        raise ValueError("Unexpected size of three-second recording")
    disk, offset = entry["disk"], entry["offset"]
    # Read one bounded contiguous range per member, including its small local header.
    if payload is None:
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
        raw = lzma.decompress((DATA / "selected-audio-index.json.xz").read_bytes())
        if digest(raw) != "69a4c50a4e399d3dddcdf114dab43b601063f712e1e61856be49cac217e1a6ae":
            raise ValueError("Published PORTIA member index checksum mismatch")
        index = json.loads(raw)
        if set(index) != set(names):
            parts = Parts(args.parts_dir)
            index = directory_entries(parts, set(names))
        save(index_path, index)
        seal(index_path)
    records = {}
    pending = []
    for name in names:
        cache = CACHE / name
        record_path = LEDGER / "members" / (name + ".json")
        entry = index.get(name)
        if entry is None:
            row = {"status": "absent_from_release_directory"}
            save(record_path, row)
            records[name] = row
            continue
        if record_path.exists() and cache.is_file():
            previous = load(record_path)
            if (previous.get("crc32") == entry["crc"] and previous.get("bytes") == entry["size"]
                    and previous.get("sha256") == file_hash(cache)):
                records[name] = previous
                continue
        source = Path(args.audio_dir) / name if args.audio_dir else cache
        if source.is_file():
            content = source.read_bytes()
            if len(content) == entry["size"] and zlib.crc32(content) == entry["crc"]:
                records[name] = store_member(name, entry, content)
                continue
            if source != cache:
                raise ValueError(f"Local source differs from the release: {name}")
        pending.append((name, entry))
    if pending:
        if parts is None:
            parts = Parts(args.parts_dir)
        batches = iter(member_batches(pending, parts.sizes))
        with ThreadPoolExecutor(max_workers=3 if not args.parts_dir else 1) as pool:
            futures = set()
            while True:
                while len(futures) < 3:
                    batch = next(batches, None)
                    if batch is None:
                        break
                    futures.add(pool.submit(fetch_batch, parts, batch))
                if not futures:
                    break
                done, futures = wait(futures, return_when=FIRST_COMPLETED)
                previous_count = len(records)
                for future in done:
                    records.update(future.result())
                if len(records) // 250 != previous_count // 250:
                    print(f"Verified or accounted for {len(records)}/{len(names)} candidate files", flush=True)
    if set(records) != set(names):
        raise ValueError("Acquisition inventory is incomplete")
    save(LEDGER / "inventory.json", records)
    seal(LEDGER / "inventory.json")
    save(RESULTS / "source-inventory.json", {
        "release": "10.5281/zenodo.21409381", "records": len(records),
        "verified": sum(r["status"] == "verified_bytes" for r in records.values()),
        "inventory_sha256": file_hash(LEDGER/"inventory.json"), "selected_index_sha256": file_hash(index_path),
        "total_verified_wav_bytes": sum(r.get("bytes", 0) for r in records.values()),
    })
    return records


def store_member(name, entry, content):
    if len(content) != entry["size"] or zlib.crc32(content) != entry["crc"]:
        raise ValueError(f"Release size/CRC mismatch: {name}")
    checksum = digest(content)
    cache = CACHE / name
    if not cache.is_file() or file_hash(cache) != checksum:
        save_bytes(cache, content)
    row = {"status": "verified_bytes", "sha256": checksum, "bytes": len(content), "crc32": entry["crc"]}
    save(LEDGER / "members" / (name + ".json"), row)
    return row


def member_batches(pending, sizes):
    """Keep each HTTP request small and all its disjoint ranges on one archive part."""
    batch = []
    last_disk, last_end = None, -1
    for item in sorted(pending, key=lambda row: (row[1]["disk"], row[1]["offset"])):
        _, entry = item
        disk, start = entry["disk"], entry["offset"]
        end = start + entry["packed"] + 1024
        crosses_disk = end > sizes[disk]
        if batch and (len(batch) >= 12 or disk != last_disk or start < last_end or crosses_disk):
            yield batch
            batch = []
        if crosses_disk:
            yield [item]
        else:
            batch.append(item)
        last_disk, last_end = disk, end
    if batch:
        yield batch


def fetch_batch(parts, batch):
    disk = batch[0][1]["disk"]
    payloads = {}
    if not parts.directory and len(batch) > 1:
        spans = [(e["offset"], e["offset"] + e["packed"] + 1023) for _, e in batch]
        try:
            payloads, total = parts.http.fetch(BASE + PART_NAMES[disk] + "?download=1", spans)
            if total != parts.sizes[disk]:
                raise ValueError("Remote archive part length changed")
        except UnsupportedRanges:
            # Some mirrors implement only a single range. Each fallback is paced and validated.
            payloads = {}
    result = {}
    for name, entry in batch:
        content = extract(parts, entry, payloads.get(entry["offset"]))
        result[name] = store_member(name, entry, content)
    return result
