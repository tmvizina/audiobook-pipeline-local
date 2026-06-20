#!/usr/bin/env python3
"""
name_and_tag_chapters.py — the final delivery step for the local audiobook pipeline.

The stitch step produces internal files like `_gen/ch00_5/ch00_5_stitched.mp3`.
This script turns each stitched chapter into a player-ready deliverable:

  1. RENAMES it to the human chapter name from the manifest
     (`<display_name>.mp3`, e.g. "Chapter 00.5 - Part I - The Burning Town.mp3"),
  2. SETS the ID3 tags so players group the book correctly:
        album        = the book title   (--album)
        title        = the chapter display name
        track        = N/total          (chapter order from the manifest)
        artist/genre = optional (--artist, default genre "Audiobook")

In the POC this was a manual step (a tagging app); this script makes it repeatable.
It never modifies the stitched originals — every deliverable is written to --out-dir.

Engine: uses ffmpeg if on PATH (copy + tag in one pass, no pip install), otherwise
falls back to the `mutagen` package. Pick explicitly with --engine.

Examples:
    # preview what would be produced (no files written)
    python scripts/name_and_tag_chapters.py \
        --manifest ../book-writer/samples/manifests/chunk_manifest.pretty.json \
        --gen-dir _gen --out-dir "Finished and named" \
        --album "The Road Beneath Dragon Wings" --dry-run

    # do it
    python scripts/name_and_tag_chapters.py \
        --manifest chunk_manifest.json --gen-dir _gen \
        --out-dir "Finished and named" --album "The Road Beneath Dragon Wings"
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def find_stitched(gen_dir: Path, source_file_id: str, suffix: str) -> Path | None:
    """Stitched file is <gen>/<id>/<id><suffix> or <gen>/<id><suffix>."""
    cands = [
        gen_dir / source_file_id / f"{source_file_id}{suffix}",
        gen_dir / f"{source_file_id}{suffix}",
    ]
    for c in cands:
        if c.is_file():
            return c
    return None


def tag_with_ffmpeg(src: Path, dest: Path, meta: dict) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c", "copy"]
    for k, v in meta.items():
        cmd += ["-metadata", f"{k}={v}"]
    cmd.append(str(dest))
    subprocess.run(cmd, check=True)


def tag_with_mutagen(src: Path, dest: Path, meta: dict) -> None:
    from mutagen.easyid3 import EasyID3  # type: ignore
    shutil.copyfile(src, dest)
    try:
        audio = EasyID3(str(dest))
    except Exception:  # noqa: BLE001  (no ID3 header yet)
        audio = EasyID3()
    # EasyID3 keys: title, album, tracknumber, artist, genre
    keymap = {"title": "title", "album": "album", "track": "tracknumber",
              "artist": "artist", "genre": "genre"}
    for k, v in meta.items():
        if k in keymap:
            audio[keymap[k]] = str(v)
    audio.save(str(dest))


def pick_engine(requested: str) -> str:
    if requested != "auto":
        return requested
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import mutagen  # noqa: F401
        return "mutagen"
    except ImportError:
        sys.exit("Neither ffmpeg (on PATH) nor the `mutagen` package is available.\n"
                 "Install one: `brew install ffmpeg`  or  `pip install mutagen`.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="chunk_manifest.json from the Book Writer repo")
    ap.add_argument("--gen-dir", required=True, help="dir holding the stitched chapter audio")
    ap.add_argument("--out-dir", required=True, help="delivery dir for the named + tagged mp3s")
    ap.add_argument("--album", required=True, help="book title (the ID3 album tag)")
    ap.add_argument("--artist", default=None, help="narrator/author (ID3 artist)")
    ap.add_argument("--genre", default="Audiobook", help="ID3 genre (default: Audiobook)")
    ap.add_argument("--stitched-suffix", default="_stitched.mp3",
                    help="suffix of stitched files (default: _stitched.mp3)")
    ap.add_argument("--engine", choices=["auto", "ffmpeg", "mutagen"], default="auto")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    args = ap.parse_args()

    manifest = json.load(open(args.manifest, encoding="utf-8"))
    sources = manifest.get("source_files", [])
    if not sources:
        sys.exit("Manifest has no 'source_files'. Is this a chunk_manifest.json?")
    total = len(sources)

    gen_dir = Path(args.gen_dir)
    out_dir = Path(args.out_dir)
    engine = pick_engine(args.engine) if not args.dry_run else args.engine

    print(f"{total} chapter(s) · album={args.album!r} · engine={engine} · "
          f"{'DRY RUN' if args.dry_run else 'writing to ' + str(out_dir)}\n")

    missing, done = [], 0
    for i, sf in enumerate(sources, start=1):
        sid = sf["source_file_id"]
        display = sf.get("display_name") or sid
        src = find_stitched(gen_dir, sid, args.stitched_suffix)
        dest = out_dir / f"{display}.mp3"
        track = f"{i}/{total}"
        if src is None:
            missing.append(sid)
            print(f"  [MISS] {sid:8s} -> {dest.name}  (no {sid}{args.stitched_suffix} under {gen_dir})")
            continue
        print(f"  [ {track:>5} ] {src}  ->  {dest.name}")
        if args.dry_run:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {"title": display, "album": args.album, "track": track, "genre": args.genre}
        if args.artist:
            meta["artist"] = args.artist
        if engine == "ffmpeg":
            tag_with_ffmpeg(src, dest, meta)
        else:
            tag_with_mutagen(src, dest, meta)
        done += 1

    print(f"\n{'Planned' if args.dry_run else 'Wrote'} {total - len(missing)} chapter(s); "
          f"{len(missing)} missing stitched audio.")
    if missing:
        print("Missing (generate/stitch these first):", ", ".join(missing))
        sys.exit(1)


if __name__ == "__main__":
    main()
