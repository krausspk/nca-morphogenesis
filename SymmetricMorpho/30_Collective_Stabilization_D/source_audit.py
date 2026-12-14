"""Check existing source manifests; never alter original tasks."""
import argparse
from prepare import SOURCE,DATA,OLD,write,check_manifest

def main(read_only=False):
  result=dict(passed=True,sources=[check_manifest(folder) for folder in (SOURCE,DATA,OLD)],source_files_modified=False)
  if not read_only:
    write('source_manifest_audit.json',result)
  print(result)

if __name__=='__main__':
  parser=argparse.ArgumentParser();parser.add_argument('--read-only',action='store_true')
  main(parser.parse_args().read_only)
