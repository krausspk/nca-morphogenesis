"""Record semantic-preserving conversion of authored scripts to two-space blocks."""
import ast
import hashlib
import json
from pathlib import Path

def main():
  root=Path(__file__).resolve().parent
  path=root/'script_formatting_audit.json'
  audit=json.loads(path.read_text()) if path.exists() else {}
  for p in root.glob('*.py'):
    if p.name=='model.py':
      continue  # Immutable original model, not newly authored code.
    old=p.read_text(encoding='utf-8-sig')
    widths=[len(s)-len(s.lstrip(' ')) for s in old.splitlines() if s.strip() and s.startswith(' ')]
    if not widths or min(widths)!=1:
      continue
    new=''.join(' '*(len(s)-len(s.lstrip(' ')))+s if s.strip() else s for s in old.splitlines(keepends=True))
    assert ast.dump(ast.parse(old))==ast.dump(ast.parse(new)),p.name
    audit[p.name]=dict(executed_or_preformat_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),semantic_AST_unchanged=True,reason='format-only two-space indentation after completed execution; no experimental rerun')
    p.write_text(new,encoding='utf-8')
    audit[p.name]['two_space_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
  path.write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
  print(f'Two-space formatting recorded for {len(audit)} scripts; AST unchanged.')

if __name__=='__main__':
  main()
