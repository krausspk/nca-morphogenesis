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
      path = (ROOT/name).resolve()
      assert ROOT in path.parents
      assert digest(path)==expected,name
      count += 1
    print(f'{count} SHA-256 entries verified.')
    return
  files = sorted(p for p in ROOT.rglob('*') if p.is_file() and
    '__pycache__' not in p.parts and p!=output and p.name!='diagnostic_correction.tar.gz')
  output.write_text(''.join(f'{digest(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in files),encoding='utf-8')
  print(f'{len(files)} SHA-256 entries written.')


if __name__=='__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('--check',action='store_true')
  main(parser.parse_args().check)
