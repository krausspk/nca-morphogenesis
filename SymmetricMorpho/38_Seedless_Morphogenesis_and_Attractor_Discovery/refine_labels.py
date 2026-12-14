"""Derived morphology labels: distinguish complete contained templates from fragments."""
from common import *

def main():
  assert not (ROOT/'shape_label_revision.json').exists()
  changes=[];hashes={}
  for filename,key in [('runs_screen.json','screen'),('runs_confirmed.json','confirmation')]:
    hashes[filename]=sha(ROOT/filename);rows=json.loads((ROOT/filename).read_text())
    for r in rows:
      s=r[key];old=s['fragment'];contained=bool(s['contained_F_placements']);s['contains_complete_F']=contained;s['complete_F_with_extra']=bool(contained and not s['exact_F']);s['fragment']=bool(not contained and s['precision']>=.5 and s['recall']>=.5)
      if s['fragment']!=old:
        changes.append(dict(file=filename,id=r['id'],old_fragment=old,new_fragment=s['fragment']))
    write(filename,rows)
  write('shape_label_revision.json',dict(reason='Complete contained F templates with extra pixels are reported separately, not mislabeled as fragments. Only derived descriptive labels; no scientific trajectory, exact-mask success criterion, canonical class or confirmation selection changed.',original_metadata_hashes=hashes,changed_flags=changes))
  print('Derived complete-template vs fragment labels clarified:',len(changes))

if __name__=='__main__':
  main()
