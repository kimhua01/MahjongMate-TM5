"""Pack the lab folder at the end of a session into ONE new zip in the home folder.

  python3 tools/collect_lab.py                 today's data/lab_MMDD
  python3 tools/collect_lab.py --date 1217     that day

Reads only; never changes or deletes anything; an existing zip is never overwritten. Replaces
the 12/15 collect_lab.py, which always packed data/lab_1215. Also packed: the code and config
that ran, the patch backup (patch1217_backup) and LOCAL_CHECK.txt with the sha256 of every
code / config file. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ITEMS = ("app", "common", "mahjong", "config", "robot", "vision", "tools", "data/demo/lab07", "data/demo/script_1221",
         "patch1217_backup", "lab_env.sh", "report_template.txt")


def files_of(p: Path):
    for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
        if f.is_file() and not f.is_symlink() and "__pycache__" not in f.parts:
            yield f


def collect(root: Path, out_dir: Path, date: str) -> Path:
    lab = root / "data" / ("lab_" + date)
    if not lab.is_dir():
        raise SystemExit("STOP: 找不到 %s，請確認日期：python3 tools/collect_lab.py --date MMDD" % lab)
    out = out_dir / ("MahjongMate_lab%s_%s.zip" % (date, datetime.now().strftime("%Y%m%d_%H%M%S")))
    notes, n = [], 0
    with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for item in ITEMS + ("data/lab_" + date,):
            p = root / item
            if not p.exists():
                notes.append("MISSING " + item)
                continue
            for f in files_of(p):
                rel = f.relative_to(root).as_posix()
                z.write(f, rel)
                n += 1
                if not rel.startswith(("data/", "patch1217_backup/")):
                    notes.append(hashlib.sha256(f.read_bytes()).hexdigest() + " " + rel)
        z.writestr("LOCAL_CHECK.txt", "\n".join(notes) + "\n")
    with zipfile.ZipFile(out) as z:
        if z.testzip():
            raise SystemExit("STOP: 壓縮檔檢查失敗，請再執行一次")
    print("已打包 %d 個檔案（%.1f MB）：\n%s" % (n, out.stat().st_size / 1e6, out))
    if not any(lab.glob("report*.txt")):
        print("注意：%s 裡沒有 report.txt" % lab)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=datetime.now().strftime("%m%d"), help="MMDD (today)")
    ap.add_argument("--out", default=str(Path.home()), help="folder for the zip (home)")
    args = ap.parse_args(argv)
    collect(ROOT, Path(args.out), args.date)
    return 0


if __name__ == "__main__":
    sys.exit(main())
