"""One zip file per set, of any size, streamed straight to Google Drive with a resumable upload (v8.21).

Why not write the zip on the Drive folder mounted in Colab (as v8.17-v8.20 did with 40 GB parts): Colab keeps a file
written there on its own disk (about 100-200 GB) before sending it, so a 690 GB or 1 TB zip cannot be written that way,
and a disconnect would start the whole file again. Here:
  * the zip bytes are made on the fly from the videos (read from the Drive mount) and sent to the Drive API in chunks,
    nothing is stored on the Colab disk;
  * the bytes are always the same for the same files (fixed date, fixed layout), so after a Colab disconnect or the
    Drive daily limit the upload continues from the last byte Drive has (Drive keeps an upload session for a week);
  * Drive creates the file only when its last byte has arrived: no broken zip is ever visible on Drive.

Zip format: stored (no compression: .mkv is already compressed), Zip64, sizes and CRC-32 after each file (data
descriptor), names UTF-8. Read by Python zipfile, Info-ZIP unzip 6, 7-Zip.
"""
import json
import os
import queue
import struct
import threading
import time
import zlib

GB = 1e9
READ = 8 << 20                      # bytes read from a video at a time
CHUNK = int(float(os.environ.get("PACK_CHUNK_MB", 128)) * (1 << 20)) // (256 << 10) * (256 << 10) or (256 << 10)  # bytes per upload request (a multiple of 256 KiB, as Drive requires)
DOS_TIME, DOS_DATE = 0, (2026 - 1980) << 9 | 1 << 5 | 1   # 2026-01-01 00:00 for every file: the same bytes every run
FF4 = 0xFFFFFFFF
DD_SIG, LH_SIG, CD_SIG = 0x08074B50, b"PK\x03\x04", b"PK\x01\x02"
DESC_LEN = 24                       # data descriptor: signature, CRC-32, 8-byte sizes


# ---------------------------------------------------------------------------------------------- the zip byte stream
class Entry:
    __slots__ = ("src", "arc", "size", "name", "flag", "hdr", "off", "data_off", "end")


class ZipLayout:
    """Where every byte of the zip comes from, for files [(source path, path in zip, bytes)]."""

    def __init__(self, files):
        self.entries, off = [], 0
        for src, arc, size in files:
            e = Entry()
            e.src, e.arc, e.size = src, arc, size
            e.name = arc.encode("utf-8")
            e.flag = 0x08 | (0x800 if not arc.isascii() else 0)
            # local header: CRC and sizes come after the data (flag 0x08); Zip64 extra field with zeros
            e.hdr = (struct.pack("<4s5H3L2H", LH_SIG, 45, e.flag, 0, DOS_TIME, DOS_DATE, 0, FF4, FF4, len(e.name), 20)
                     + e.name + struct.pack("<2H2Q", 1, 16, 0, 0))
            e.off, e.data_off = off, off + len(e.hdr)
            e.end = e.data_off + size + DESC_LEN
            off = e.end
            self.entries.append(e)
        self.cd_off = off
        self.cd_len = sum(46 + len(e.name) + 28 for e in self.entries)
        self.total = self.cd_off + self.cd_len + 56 + 20 + 22

    def central(self, crcs):
        """Central directory + Zip64 end records + end record."""
        out = bytearray()
        for e in self.entries:
            out += struct.pack("<4s4B4H3L5H2L", CD_SIG, 45, 3, 45, 0, e.flag, 0, DOS_TIME, DOS_DATE, crcs[e.arc],
                               FF4, FF4, len(e.name), 28, 0, 0, 0, 0o100644 << 16, FF4)
            out += e.name + struct.pack("<2H3Q", 1, 24, e.size, e.size, e.off)
        n, z64 = len(self.entries), self.cd_off + self.cd_len
        out += struct.pack("<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, n, n, self.cd_len, self.cd_off)
        out += struct.pack("<4sLQL", b"PK\x06\x07", 0, z64, 1)
        out += struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, min(n, 0xFFFF), min(n, 0xFFFF),
                           min(self.cd_len, FF4), min(self.cd_off, FF4), 0)
        assert len(out) == self.total - self.cd_off
        return bytes(out)

    def stream(self, start, crcs):
        """The zip bytes from offset `start` on. crcs {path in zip: CRC-32} is filled as files are read; the CRC of a
        file before `start` that is not in it is computed again by reading that file."""
        for e in self.entries:
            if os.path.getsize(e.src) != e.size:
                raise SystemExit(f"{e.src} changed size since the plan: run again")
            if e.end <= start:
                if e.arc not in crcs:
                    crcs[e.arc] = file_crc(e.src, e.size)
                continue
            if start < e.data_off:
                yield e.hdr[max(0, start - e.off):]
            skip = max(0, start - e.data_off)            # bytes of this file already on Drive
            if skip < e.size:
                crc = file_crc(e.src, skip) if skip else 0
                with open(e.src, "rb") as f:
                    f.seek(skip)
                    left = e.size - skip
                    while left:
                        b = f.read(min(READ, left))
                        if not b:
                            raise SystemExit(f"{e.src}: shorter than {e.size} bytes")
                        crc = zlib.crc32(b, crc)
                        left -= len(b)
                        yield b
                crcs[e.arc] = crc
            elif e.arc not in crcs:
                crcs[e.arc] = file_crc(e.src, e.size)
            desc = struct.pack("<2L2Q", DD_SIG, crcs[e.arc], e.size, e.size)
            yield desc[max(0, start - (e.data_off + e.size)):]
        yield self.central(crcs)[max(0, start - self.cd_off):]


def file_crc(path, n):
    crc = 0
    with open(path, "rb") as f:
        while n:
            b = f.read(min(READ, n))
            if not b:
                raise SystemExit(f"{path}: shorter than expected")
            crc = zlib.crc32(b, crc)
            n -= len(b)
    return crc


def write_local(layout, path):
    """The same bytes into a local file (tests, and a check against Python zipfile)."""
    crcs = {}
    with open(path, "wb") as f:
        for b in layout.stream(0, crcs):
            f.write(b)


# ------------------------------------------------------------------------------------------------- Google Drive API
class DriveError(Exception):
    def __init__(self, msg, code=0):
        super().__init__(msg)
        self.code = code

    @property
    def busy(self):  # worth trying again: Drive overloaded or rate limited
        return self.code >= 500 or self.code == 429


class Drive:
    """The few Drive v3 calls needed. In Colab: google.colab.auth.authenticate_user() first (in the notebook)."""

    def __init__(self, base=None, session=None):
        import requests
        self.base = (base or os.environ.get("PACK_DRIVE_API") or "https://www.googleapis.com").rstrip("/")
        if session is None:
            if self.base.startswith("https://www.googleapis.com"):
                import google.auth
                from google.auth.transport.requests import AuthorizedSession
                creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
                session = AuthorizedSession(creds)
            else:                                   # a local test server
                session = requests.Session()
        self.s = session
        self.net_errors = (requests.ConnectionError, requests.Timeout)

    def _check(self, r, what):
        if r.status_code >= 400:
            raise DriveError(f"{what}: HTTP {r.status_code} {r.text[:400]}", r.status_code)
        return r

    def children(self, parent, name=None, folders=False):
        q = [f"'{parent}' in parents", "trashed = false"]
        if name is not None:
            q.append("name = '" + name.replace("\\", "\\\\").replace("'", "\\'") + "'")
        if folders:
            q.append("mimeType = 'application/vnd.google-apps.folder'")
        out, token = [], None
        while True:
            p = {"q": " and ".join(q), "fields": "nextPageToken, files(id, name, size, mimeType)", "pageSize": 1000,
                 "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}
            if token:
                p["pageToken"] = token
            j = self._check(self.s.get(f"{self.base}/drive/v3/files", params=p, timeout=120), "list").json()
            out += j.get("files", [])
            token = j.get("nextPageToken")
            if not token:
                return out

    def folder(self, mount_path):
        """Drive id of a folder given as its Colab path /content/drive/MyDrive/a/b (made if missing)."""
        rel = mount_path.replace("\\", "/").split("/MyDrive", 1)
        if len(rel) != 2:
            raise SystemExit(f"{mount_path}: the zips must go under /content/drive/MyDrive/")
        fid = "root"
        for part in [p for p in rel[1].split("/") if p]:
            got = self.children(fid, part, folders=True)
            if got:
                fid = got[0]["id"]
            else:
                r = self.s.post(f"{self.base}/drive/v3/files", params={"supportsAllDrives": "true"}, timeout=120,
                                json={"name": part, "mimeType": "application/vnd.google-apps.folder", "parents": [fid]})
                fid = self._check(r, f"make folder {part}").json()["id"]
        return fid

    def start(self, parent, name):
        r = self.s.post(f"{self.base}/upload/drive/v3/files",   # (v8.26) fields: else the answer has no size
                        params={"uploadType": "resumable", "supportsAllDrives": "true",
                                "fields": "id,name,size"}, timeout=120,
                        headers={"X-Upload-Content-Type": "application/zip"},
                        json={"name": name, "parents": [parent], "mimeType": "application/zip"})
        self._check(r, f"start upload of {name}")
        return r.headers["Location"]

    def _answer(self, r):
        """('done', file) | ('partial', bytes Drive has) | ('gone', None)"""
        if r.status_code in (200, 201):
            return "done", r.json()
        if r.status_code == 308:
            rng = r.headers.get("Range")
            return "partial", int(rng.rsplit("-", 1)[1]) + 1 if rng else 0
        if r.status_code in (404, 410):
            return "gone", None
        raise DriveError(f"upload: HTTP {r.status_code} {r.text[:400]}", r.status_code)

    def status(self, uri):
        return self._answer(self.s.put(uri, headers={"Content-Range": "bytes */*", "Content-Length": "0"},
                                       timeout=120))

    def put(self, uri, start, data, total=None):
        rng = f"bytes {start}-{start + len(data) - 1}/{total if total is not None else '*'}" if data \
            else f"bytes */{total}"
        return self._answer(self.s.put(uri, data=data, timeout=600,
                                       headers={"Content-Range": rng, "Content-Length": str(len(data))}))

    def meta(self, file_id):
        """(v8.26) id, name, size of a file (the end of an upload answers only id and name unless fields is asked)."""
        r = self.s.get(f"{self.base}/drive/v3/files/{file_id}", timeout=120,
                       params={"fields": "id,name,size", "supportsAllDrives": "true"})
        return self._check(r, "file size").json()

    def tail(self, file_id, n, size):
        """The last n bytes of a file of `size` bytes (an explicit range: bytes=<first>-<last>)."""
        r = self.s.get(f"{self.base}/drive/v3/files/{file_id}", timeout=300,
                       headers={"Range": f"bytes={size - n}-{size - 1}"},
                       params={"alt": "media", "supportsAllDrives": "true"})
        return self._check(r, "read back").content[-n:]


# ------------------------------------------------------------------------------------------------------ the upload
def _reader(gen, q):
    """Reads the videos in a thread while the previous chunk is being sent."""
    try:
        for b in gen:
            if b:
                q.put(b)
        q.put(None)
    except BaseException as e:  # noqa: BLE001  (given to the uploading thread)
        q.put(e)


def log(*a):
    print(*a, flush=True)


def upload(drive, parent, name, layout, state_path, chunk=CHUNK):
    """Send `layout` to Drive as `name` in folder `parent`, continuing the upload of an earlier run when the state file
    says there is one. Returns (the Drive file: dict with id, size; crcs {path in zip: CRC-32})."""
    state = json.load(open(state_path, encoding="utf-8")) if os.path.exists(state_path) else {}
    if state.get("total") != layout.total or state.get("name") != name:   # another plan: start again
        state = {}
    crcs = state.get("crcs", {})
    uri, have = state.get("uri"), 0
    if uri:
        st, val = _retry(drive, lambda: drive.status(uri))
        if st == "done":
            return val, crcs
        if st == "partial":
            have = val
            log(f"   continuing: {have / GB:.1f} of {layout.total / GB:.1f} GB already on Drive")
        else:
            log("   the upload session of the last run has expired (Drive keeps it a week): this file starts again")
            uri = None
    if not uri:
        uri, have = drive.start(parent, name), 0

    def save(sent):
        tmp = state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"name": name, "total": layout.total, "uri": uri, "sent": sent, "crcs": crcs}, f)
        os.replace(tmp, state_path)

    save(have)
    q = queue.Queue(maxsize=max(2, 2 * chunk // READ))
    threading.Thread(target=_reader, args=(layout.stream(have, crcs), q), daemon=True).start()
    buf, pos, read_all = bytearray(), have, False    # buf holds the bytes from offset pos
    t0, sent0, last_save, last_log, idle = time.time(), have, time.time(), time.time(), 0
    while True:
        if not read_all:
            b = q.get()
            if isinstance(b, BaseException):
                raise b
            if b is None:
                read_all = True
            else:
                buf += b
                if len(buf) < chunk:
                    continue
        n = len(buf) if read_all else len(buf) // chunk * chunk
        st, val = _send(drive, uri, pos, bytes(buf[:n]), layout.total if read_all else None)
        if st == "done":
            save(layout.total)
            return val, crcs
        if st == "gone":
            raise DriveError("Drive dropped the upload session in the middle: run again (this file starts again)")
        if val < pos or val > pos + n:
            raise DriveError(f"Drive has {val} bytes, expected {pos}..{pos + n}")
        idle = idle + 1 if val == pos else 0
        if idle > 8:
            raise DriveError("Drive keeps no more bytes of this file: run again (the upload continues)")
        del buf[:val - pos]                          # Drive may keep less than was sent: the rest goes again
        pos = val
        now = time.time()
        if now - last_save > 60:
            save(pos)
            last_save = now
        if now - last_log > 60:
            rate = (pos - sent0) / max(now - t0, 1e-3)
            log(f"   {pos / GB:7.1f} / {layout.total / GB:.1f} GB  {rate / 1e6:.0f} MB/s  "
                f"about {(layout.total - pos) / max(rate, 1) / 3600:.1f} h left")
            last_log = now


def _send(drive, uri, pos, data, total):
    """One chunk. On network errors or a busy Drive: wait, ask Drive how much it has, and let the caller go on."""
    for k in range(8):
        try:
            return drive.put(uri, pos, data, total)
        except DriveError as e:
            if not e.busy:                           # 4xx: daily upload limit, Drive full, no access ...
                raise
            log(f"   Drive busy (HTTP {e.code}), retrying")
        except drive.net_errors as e:
            log(f"   network error ({type(e).__name__}), retrying")
        time.sleep(min(2 ** k, 60))
        st, val = _retry(drive, lambda: drive.status(uri))
        if st != "partial" or val != pos:
            return st, val
    raise DriveError("Drive did not take the chunk after 8 tries: run again (the upload continues)")


def _retry(drive, f):
    for k in range(8):
        try:
            return f()
        except drive.net_errors as e:
            log(f"   network error ({type(e).__name__}), retrying")
        except DriveError as e:
            if not e.busy:
                raise
            log(f"   Drive busy (HTTP {e.code}), retrying")
        time.sleep(min(2 ** k, 60))
    raise DriveError("Drive does not answer: run again later (the upload continues)")


def check_uploaded(drive, f, layout, crcs):
    """None if the file on Drive has the planned size and ends with the planned central directory (every name, size
    and CRC-32); else what differs. Without every CRC (an earlier run finished the upload) only the size is checked."""
    if f.get("size") is None:            # (v8.26) the end of an upload answers only id and name: ask for the size
        f = drive.meta(f["id"])
    if int(f.get("size", -1)) != layout.total:
        return f"size on Drive {f.get('size')} != {layout.total}"
    if any(e.arc not in crcs for e in layout.entries):
        return None
    want = layout.central(crcs)
    got = drive.tail(f["id"], len(want), layout.total)
    return None if got == want else "the end of the file read back from Drive differs"
