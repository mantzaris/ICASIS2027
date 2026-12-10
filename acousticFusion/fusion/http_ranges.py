"""Read bounded HTTP byte ranges. Accept both MIME CRLF and CERN EOS LF framing."""
import http.client
import re
import threading
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime


class UnsupportedRanges(ValueError):
    """The server cannot return the requested byte envelope."""


def content_range(value):
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value, re.IGNORECASE)
    if not match:
        raise UnsupportedRanges("Response does not specify an exact Content-Range")
    return tuple(map(int, match.groups()))


def read_body(response, spans):
    """Read binary payloads by Content-Range length, never by scanning audio for a boundary."""
    if response.status != 206:
        raise UnsupportedRanges(f"Expected HTTP 206 for bounded ranges, got {response.status}")
    if len(spans) == 1:
        (start, stop), = spans
        first, last, total = content_range(response.headers.get("Content-Range", ""))
        if (first, last) != (start, stop) or last >= total:
            raise UnsupportedRanges("Single range differs from request")
        body = response.read(last-first+2)
        if len(body) != last-first+1:
            raise OSError("Truncated byte range")
        return {start: body}, total

    wanted = set(spans)
    bodies = {}
    total = None

    def line():
        raw = response.readline(2049)
        if not raw or len(raw) > 2048:
            raise UnsupportedRanges("Invalid multipart framing or truncated response")
        return raw.rstrip(b"\r\n")

    delimiter = line()
    if not delimiter:
        delimiter = line()
    if not delimiter.startswith(b"--") or len(delimiter) > 200:
        raise UnsupportedRanges("Missing multipart boundary")
    for _ in spans:
        headers = {}
        for _ in range(16):
            field = line()
            if not field:
                break
            name, separator, value = field.partition(b":")
            if not separator:
                raise UnsupportedRanges("Malformed range headers")
            headers[name.lower()] = value.strip().decode("ascii")
        else:
            raise UnsupportedRanges("Too many multipart headers")
        first, last, size = content_range(headers.get(b"content-range", ""))
        if (first, last) not in wanted or last >= size or total not in (None, size):
            raise UnsupportedRanges("Unexpected, repeated or inconsistent multipart range")
        wanted.remove((first, last))
        total = size
        block = response.read(last-first+1)
        if len(block) != last-first+1:
            raise OSError("Incomplete multipart payload")
        bodies[first] = block
        if line() != b"" or line() != delimiter + (b"--" if not wanted else b""):
            raise UnsupportedRanges("Missing multipart separator")
    return bodies, total


class RangeClient:
    def __init__(self):
        self.lock = threading.Lock()
        self.next_request = 0.

    def defer(self, seconds):
        with self.lock:
            self.next_request = max(self.next_request, time.monotonic() + seconds)

    def pace(self):
        while True:
            with self.lock:
                wait = self.next_request - time.monotonic()
                if wait <= 0:
                    self.next_request = time.monotonic() + .8
                    return
            time.sleep(wait)

    def fetch(self, url, spans):
        ranges = ",".join(f"{start}-{stop}" for start, stop in spans)
        request = urllib.request.Request(url, headers={
            "Range": "bytes=" + ranges, "Accept-Encoding": "identity",
            "User-Agent": "ICASIS-port-acoustics/1.0 (public research)",
        })
        for attempt in range(5):
            self.pace()
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    return read_body(response, spans)
            except (OSError, http.client.HTTPException) as error:
                status = getattr(error, "code", None)
                if attempt == 4 or status in (401, 403, 404):
                    raise
                if status == 416 and len(spans) > 1:
                    raise UnsupportedRanges("Server declined a multipart request") from error
                delay = 2 ** attempt
                if isinstance(error, urllib.error.HTTPError) and error.headers.get("Retry-After"):
                    value = error.headers["Retry-After"]
                    try:
                        delay = float(value)
                    except ValueError:
                        delay = max(0, parsedate_to_datetime(value).timestamp() - time.time())
                self.defer(delay)
