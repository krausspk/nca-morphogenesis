"""Verify existing source manifests without changing any source file."""
import argparse
from prepare import ROOT,SOURCE,OLD,sha,write

def main(read_only=False):
  results=[]
  for folder in (SOURCE,OLD):
    manifest=folder/'manifest.sha256';count=0
    for line in manifest.read_text(encoding='utf-8').splitlines():
      expected,name=line.split('  ',1);path=(folder/name).resolve()
      assert folder.resolve() in path.parents and sha(path)==expected,str(path)
      count+=1
    results.append(dict(folder=folder.name,manifest_sha256=sha(manifest),verified_entries=count))
  result=dict(passed=True,source_manifests=results,source_files_modified=False)
  if not read_only:
    write('source_manifest_audit.json',result)
  print(result)

if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('--read-only',action='store_true')
  main(p.parse_args().read_only)
