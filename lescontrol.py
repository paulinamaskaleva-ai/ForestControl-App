"""v2 paired optimization release: local app and reproducible experiment."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,json,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command')
 a=sub.add_parser('compare');a.add_argument('data');a.add_argument('--out',required=True);a.add_argument('--reg-trials',type=int,default=16);a.add_argument('--det-trials',type=int,default=10)
 a=sub.add_parser('predict');a.add_argument('workbook');a.add_argument('--out',required=True);a.add_argument('--models');a.add_argument('--policy',choices=['v2','recall90'])
 a=sub.add_parser('serve');a.add_argument('--port',type=int,default=8000);a.add_argument('--models');a.add_argument('--policy',choices=['v2','recall90'])
 a=p.parse_args();cmd=a.command or 'serve'
 if cmd=='compare':
  from optimize_v2 import run
  run(a.data,a.out,a.reg_trials,a.det_trials)
 elif cmd=='predict':
  from workbook_engine import InventoryEngine
  out=Path(a.out)
  if out.exists() and any(out.iterdir()):raise ValueError('Нужна пустая папка отчёта.')
  r=InventoryEngine(a.models,a.policy).analyze(a.workbook,out,lambda n,s:print(n,s,flush=True));print(json.dumps(r['summary'],ensure_ascii=False,indent=2))
 else:
  from web_server import main as serve
  sys.argv=[sys.argv[0],'--port',str(getattr(a,'port',8000))]
  if getattr(a,'policy',None):sys.argv+=['--policy',a.policy]
  if getattr(a,'models',None):sys.argv+=['--models',a.models]
  serve()
if __name__=='__main__':main()
