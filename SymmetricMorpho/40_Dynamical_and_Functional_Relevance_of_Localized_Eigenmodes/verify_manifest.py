"""Read-only integrity check; usable on either complete Task40 copy."""
from pathlib import Path
import hashlib
import json

def main():
  root=Path(__file__).resolve().parent
  count=0
  for line in (root/'manifest.sha256').read_text(encoding='utf-8').splitlines():
    expected,name=line.split('  ',1)
    path=(root/name).resolve()
    assert root==path.parent or root in path.parents,name
    digest=hashlib.sha256()
    with path.open('rb') as f:
      for chunk in iter(lambda:f.read(2**20),b''):
        digest.update(chunk)
    assert digest.hexdigest()==expected,name
    count+=1
  print(json.dumps(dict(status='passed',manifest_files=count,root=str(root))))

if __name__=='__main__':
  main()
