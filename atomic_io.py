"""Publish completed output files atomically; no estimator or metric changes."""
import json,os,tempfile
from pathlib import Path
import joblib

def _temporary(path):
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+target.name+'.',suffix='.writing',dir=target.parent);os.close(fd)
    return target,Path(name)

def atomic_dataframe_csv(frame,path,*args,**kwargs):
    target,temp=_temporary(path)
    if 'compression' not in kwargs:kwargs['compression']='gzip' if str(target).endswith('.gz') else None
    try:
        result=frame.to_csv(temp,*args,**kwargs)
        with open(temp,'rb') as handle:os.fsync(handle.fileno())
        os.replace(temp,target);return result
    finally:
        if temp.exists():temp.unlink()

def atomic_joblib_dump(value,path,*args,**kwargs):
    target,temp=_temporary(path)
    try:
        joblib.dump(value,temp,*args,**kwargs);os.replace(temp,target);return [str(target)]
    finally:
        if temp.exists():temp.unlink()

def atomic_json(path,value):
    target,temp=_temporary(path)
    try:
        temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(temp,target)
    finally:
        if temp.exists():temp.unlink()
