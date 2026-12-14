"""Verify all existing experiment manifests from Task20 through30."""
import argparse
from prepare import ROOT,sha,write

def main(read_only=False):
  results=[]
  for number in range(20,31):
    folders=list(ROOT.parent.glob(f'{number}_*'));assert len(folders)==1
    folder=folders[0];manifest=folder/'manifest.sha256';n=0
    for line in manifest.read_text(encoding='utf-8').splitlines():
      expected,name=line.split('  ',1);path=(folder/name).resolve()
      assert folder.resolve() in path.parents and sha(path)==expected,str(path)
      n+=1
    results.append(dict(folder=folder.name,entries=n,manifest_sha256=sha(manifest)))
  result=dict(passed=True,tasks20_through30=results,source_files_changed=False)
  if not read_only:
    write('source_manifest_audit.json',result)
  print(result)

if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('--read-only',action='store_true');main(p.parse_args().read_only)
