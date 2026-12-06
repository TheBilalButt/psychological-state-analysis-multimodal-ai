"""
DAIC-WOZ Dataset Automated Downloader & Extractor
Psychological State Analysis Using Multimodal AI - COMSATS University Wah

Downloads official DAIC-WOZ participant archives from USC ICT repository:
https://dcapswoz.ict.usc.edu/wwwdaicwoz/

Extracts:
- Audio: {ID}_AUDIO.wav
- Acoustic features: {ID}_COVAREP.csv, {ID}_FORMANT.csv
- Visual features: {ID}_CLNF_features.txt (OpenFace Action Units & Head Tilt)
- Transcripts: {ID}_TRANSCRIPT.csv (Ellie vs Participant timestamped utterances)
"""

import io
import os
import sys
import time
import shutil
import urllib.request
import zipfile
import requests
import pandas as pd
from pathlib import Path

BASE_URL = "https://dcapswoz.ict.usc.edu/wwwdaicwoz"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "daic_woz"
RAW_ZIP_DIR = DATA_DIR / "raw_zips"
PARTICIPANTS_DIR = DATA_DIR / "participants"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_ZIP_DIR.mkdir(parents=True, exist_ok=True)
PARTICIPANTS_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
}
NEEDED_SUFFIXES = (
    "_TRANSCRIPT.csv",
    "_COVAREP.csv",
    "_FORMANT.csv",
    "_CLNF_AUs.txt",
    "_CLNF_pose.txt",
    "_CLNF_gaze.txt",
    "_AUDIO.wav",
    "_CLNF_features3D.txt",
)


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests with tail & block caching."""

    def __init__(self, url: str, session: requests.Session, tail_bytes: int = 65536):
        self.url = url
        self.session = session
        self.pos = 0
        resp = self.session.head(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        self.size = int(resp.headers["Content-Length"])
        self.tail_start = max(0, self.size - tail_bytes)
        self.tail_buf = self._fetch_range(self.tail_start, self.size - 1)
        self.block_start = -1
        self.block_buf = b""

    def _fetch_range(self, start: int, end: int) -> bytes:
        h = dict(HEADERS)
        h["Range"] = f"bytes={start}-{end}"
        r = self.session.get(self.url, headers=h, timeout=120)
        if r.status_code not in (200, 206):
            r.raise_for_status()
        return r.content

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self.pos
        end = min(self.size - 1, self.pos + size - 1)
        need = end - self.pos + 1
        if need <= 0:
            return b""

        # Serve from tail cache if fully inside tail
        if self.pos >= self.tail_start:
            off = self.pos - self.tail_start
            data = self.tail_buf[off : off + need]
            self.pos += len(data)
            return data

        # Serve from block cache if inside current block
        if self.block_start <= self.pos and (end < self.block_start + len(self.block_buf)):
            off = self.pos - self.block_start
            data = self.block_buf[off : off + need]
            self.pos += len(data)
            return data

        # Fetch at least 2 MB per request to minimize round-trips
        fetch_end = min(self.size - 1, max(end, self.pos + 2 * 1024 * 1024 - 1))
        self.block_start = self.pos
        self.block_buf = self._fetch_range(self.pos, fetch_end)
        data = self.block_buf[:need]
        self.pos += len(data)
        return data


def is_participant_extracted(participant_id: int) -> bool:
    pid = int(participant_id)
    return (
        (PARTICIPANTS_DIR / f"{pid}_TRANSCRIPT.csv").exists()
        and (PARTICIPANTS_DIR / f"{pid}_COVAREP.csv").exists()
        and (PARTICIPANTS_DIR / f"{pid}_AUDIO.wav").exists()
        and (PARTICIPANTS_DIR / f"{pid}_CLNF_features3D.txt").exists()
    )


def download_participant(participant_id: int, keep_zip: bool = False, skip_heavy: bool = True) -> bool:
    """
    Downloads and extracts only the needed multimodal feature files for a participant
    via HTTP Range requests (skipping ~500MB HOG/raw-wav files for 30x speedup).
    """
    pid = int(participant_id)
    zip_name = f"{pid}_P.zip"
    url = f"{BASE_URL}/{zip_name}"

    if is_participant_extracted(pid):
        return True

    for attempt in range(1, 4):
        try:
            with requests.Session() as sess:
                rf = HTTPRangeFile(url, sess)
                with zipfile.ZipFile(rf, "r") as zip_ref:
                    for member in zip_ref.infolist():
                        if skip_heavy and not any(member.filename.endswith(s) for s in NEEDED_SUFFIXES):
                            continue
                        target_file = PARTICIPANTS_DIR / member.filename
                        if target_file.exists() and target_file.stat().st_size == member.file_size:
                            continue
                        zip_ref.extract(member, PARTICIPANTS_DIR)
            return True
        except Exception as e:
            print(f"[!] Attempt {attempt}/3 error downloading participant {pid}: {e}", flush=True)
            time.sleep(2 * attempt)
    return False


def download_balanced_cohort(num_depressed: int = 5, num_control: int = 5):
    """
    Downloads a balanced cohort of depressed (PHQ8 >= 10) and non-depressed control (PHQ8 < 10) participants.
    """
    train_csv = DATA_DIR / "train_split.csv"
    if not train_csv.exists():
        url = f"{BASE_URL}/train_split_Depression_AVEC2017.csv"
        urllib.request.urlretrieve(url, train_csv)

    df = pd.read_csv(train_csv)
    depressed = df[df["PHQ8_Binary"] == 1]["Participant_ID"].tolist()[:num_depressed]
    controls = df[df["PHQ8_Binary"] == 0]["Participant_ID"].tolist()[:num_control]

    selected = depressed + controls
    print(f"[*] Starting download of balanced cohort ({len(depressed)} depressed, {len(controls)} controls): {selected}")

    successes = []
    for pid in selected:
        success = download_participant(pid)
        if success:
            successes.append(pid)
        time.sleep(1)

    print(f"\n[✓] Completed: {len(successes)}/{len(selected)} participants ready at {PARTICIPANTS_DIR}")
    return successes


def download_all_splits(max_workers: int = 6, splits=("train_split.csv", "dev_split.csv", "full_test_split.csv")):
    """Downloads all participants across train, dev, and test splits in parallel."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    pids = []
    for split_name in splits:
        csv_path = DATA_DIR / split_name
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            col = "Participant_ID" if "Participant_ID" in df.columns else "participant_ID"
            pids.extend(df[col].dropna().astype(int).tolist())

    unique_pids = list(dict.fromkeys(pids))
    pending = [pid for pid in unique_pids if not is_participant_extracted(pid)]
    print(f"[*] Total participants: {len(unique_pids)} | Already extracted: {len(unique_pids) - len(pending)} | Pending: {len(pending)}", flush=True)

    if not pending:
        return unique_pids

    done = 0
    failed = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(download_participant, pid, False, True): pid for pid in pending}
        for fut in as_completed(futures):
            pid = futures[fut]
            ok = False
            try:
                ok = fut.result()
            except Exception as exc:
                print(f"[!] Exception for {pid}: {exc}", flush=True)
            done += 1
            if not ok:
                failed.append(pid)
            if done % 10 == 0 or done == len(pending):
                print(f"[*] Progress: {done}/{len(pending)} completed (failed: {len(failed)})", flush=True)

    print(f"[✓] Download batch finished. Failed: {failed}", flush=True)
    return failed


if __name__ == "__main__":
    download_all_splits(max_workers=6)
