import argparse
import glob
import io
import os
import tarfile


class _ConcatReader(io.RawIOBase):
    """Read several split files as one stream (like `cat a b c`)."""

    def __init__(self, files):
        self.files, self.f = list(files), None

    def readable(self):
        return True

    def readinto(self, b):
        while True:
            if self.f is None:
                if not self.files:
                    return 0
                self.f = open(self.files.pop(0), 'rb')
            n = self.f.readinto(b)
            if n:
                return n
            self.f.close()
            self.f = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('repo', help='Path to the cloned RAoPT_data repository')
    parser.add_argument('--dataset', default='tdrive', help='tdrive, geolife or all')
    parser.add_argument('--out', default='.', help='Directory in which processed_csv/ is created')
    args = parser.parse_args()

    parts = sorted(glob.glob(os.path.join(args.repo, 'compressed', 'processed_csv.part.tar.gz.*')))
    if not parts:
        raise SystemExit("No archive parts found. Did you clone RAoPT_data completely?")
    print(f"Reading {len(parts)} archive parts...")
    stream = io.BufferedReader(_ConcatReader(parts), buffer_size=1 << 20)
    prefix = 'processed_csv/' if args.dataset == 'all' else f'processed_csv/{args.dataset}/'
    with tarfile.open(fileobj=stream, mode='r|gz') as tar:
        for member in tar:
            name = os.path.basename(member.name)
            if not member.isfile() or not member.name.startswith(prefix) or name.startswith('._') \
                    or name == '.DS_Store':
                continue
            target = os.path.join(args.out, *member.name.split('/'))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            print(f"  {member.name} ({member.size / 1e6:.0f} MB)")
            with tar.extractfile(member) as src, open(target, 'wb') as dst:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
    print("Done.")


if __name__ == '__main__':
    main()
