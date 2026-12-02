#!/usr/bin/env python3
"""
Convert old .avi clips to browser-playable .mp4 and describe each one.

Usage:
    python3 convert_clips.py               # convert, keep the .avi originals
    python3 convert_clips.py --delete-avi  # convert, then delete each .avi
"""

from __future__ import annotations

import argparse
import glob
import os

import cv2

import config
from clip_analyzer import ClipAnalyzer


def convert(avi_path: str) -> str | None:
    mp4_path = os.path.splitext(avi_path)[0] + ".mp4"
    if os.path.exists(mp4_path):
        return mp4_path

    cap = cv2.VideoCapture(avi_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or config.FPS
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*config.VIDEO_CODEC), fps, (w, h))
    frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(frame)
        frames += 1
    cap.release()
    out.release()

    if frames == 0:
        os.remove(mp4_path)
        return None
    # Keep the original timestamp so clips stay in the right order
    st = os.stat(avi_path)
    os.utime(mp4_path, (st.st_atime, st.st_mtime))
    return mp4_path


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--delete-avi", action="store_true",
                   help="Delete each .avi after it converts successfully")
    args = p.parse_args()

    avis = sorted(glob.glob(os.path.join(config.RECORDINGS_DIR, "clip_*.avi")))
    if not avis:
        print("No .avi clips found.")
        return

    analyzer = ClipAnalyzer()
    for avi in avis:
        mp4 = convert(avi)
        name = os.path.basename(avi)
        if mp4 is None:
            print(f"{name}: unreadable, skipped")
            continue
        info = analyzer.analyze(mp4)
        print(f"{os.path.basename(mp4)}: {info['summary']}")
        if args.delete_avi:
            os.remove(avi)

    print(f"\nDone. Converted {len(avis)} clip(s).")
    if not args.delete_avi:
        print("Originals kept; run with --delete-avi to remove them.")


if __name__ == "__main__":
    main()
