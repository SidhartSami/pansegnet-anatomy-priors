"""Download the public PanSegData MRI release from the Open Science Framework (https://osf.io/kysnj/, licence CC BY-NC 4.0, please cite Zhang et al. 2025).

Usage:
    python scripts/data/download_pansegdata.py --out data/pansegdata --what license meta t1        # T1 only (4.3 GB)
    python scripts/data/download_pansegdata.py --out data/pansegdata --what license meta t1 t2     # T1 and T2 (about 5.9 GB)

Files are streamed to disk with a size check and are skipped if already complete. T1 and T2 archives are unzipped next to the download (use --no-unzip to keep the zip only).
Naming note: the centre prefixes in the extracted files are NYU, MCF (centres 1-2, training), and NWU, AHN, MCA (centres 3-5, external test)."""
import argparse
import os
import sys
import urllib.request
import zipfile

FILES = {
    'license': ('LICENSE.txt', 'https://osf.io/download/c9hkm/', 1113),
    'meta': ('T1-name_mapping.json', 'https://osf.io/download/czn6d/', 20825),
    't1': ('t1.zip', 'https://osf.io/download/ch8ay/', 4339937429),
    't2': ('t2.zip', 'https://osf.io/download/bre8p/', 1551270735),
}


def fetch(url, dest, expected):
    if os.path.isfile(dest) and os.path.getsize(dest) == expected:
        print(f'skip (complete): {dest}')
        return
    print(f'downloading {url} -> {dest} ({expected / 1e6:.1f} MB)')
    tmp = dest + '.part'
    with urllib.request.urlopen(url) as r, open(tmp, 'wb') as f:
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if expected > 5e7 and done % (200 << 20) < (1 << 20):
                print(f'  {done / 1e6:.0f} / {expected / 1e6:.0f} MB', flush=True)
    if os.path.getsize(tmp) != expected:
        raise SystemExit(f'size mismatch for {dest}: got {os.path.getsize(tmp)}, expected {expected}')
    os.replace(tmp, dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--what', nargs='+', choices=sorted(FILES), default=['license', 'meta', 't1'])
    ap.add_argument('--no-unzip', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for key in a.what:
        name, url, size = FILES[key]
        dest = os.path.join(a.out, name)
        fetch(url, dest, size)
        if key in ('t1', 't2') and not a.no_unzip:
            target = os.path.join(a.out, key)
            if not os.path.isdir(target):
                print(f'unzipping {dest} -> {target}')
                with zipfile.ZipFile(dest) as z:
                    z.extractall(target)
    print('done')


if __name__ == '__main__':
    sys.exit(main())
