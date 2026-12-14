"""Write or verify SHA-256 for the complete delivered experiment, excluding caches."""

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def digest(path):
  h = hashlib.sha256()
  with path.open('rb') as f:
    for chunk in iter(lambda:f.read(2**20),b''):
      h.update(chunk)
  return h.hexdigest()


def main(check=False):
  output = ROOT/'manifest.sha256'
  if check:
    count = 0
    for line in output.read_text(encoding='utf-8').splitlines():
      expected,name = line.split('  ',1)
      relative = Path(name)
      assert not relative.is_absolute() and '..' not in relative.parts
      candidate = ROOT/relative
      path = candidate.resolve()
      approved_storage = Path('/data/claus/private/SymmetricMorpho')/ROOT.name/relative.name
      private_archive = (candidate.is_symlink() and name in ['W_relaxation.npz','F0_relaxation.npz']
        and path==approved_storage)
      assert ROOT in path.parents or private_archive
      assert digest(path)==expected,name
      count += 1
    print(f'{count} SHA-256 entries verified.')
    return
  files = sorted(p for p in ROOT.rglob('*') if p.is_file() and
    '__pycache__' not in p.parts and p!=output)
  output.write_text(''.join(f'{digest(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in files),encoding='utf-8')
  print(f'{len(files)} SHA-256 entries written.')


if __name__=='__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('--check',action='store_true')
  main(parser.parse_args().check)
