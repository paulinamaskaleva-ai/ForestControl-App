"""Local website. Run: python3 web_server.py then open http://127.0.0.1:8000."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import shutil
import threading
import time
import traceback
from urllib.parse import urlparse,parse_qs
from zipfile import ZipFile,ZIP_DEFLATED
import pandas as pd
from workbook_engine import InventoryEngine,MAX_UPLOAD,records,ROOT

class JobStore:
    def __init__(self,engine,runs):
        self.engine=engine;self.runs=Path(runs);self.runs.mkdir(parents=True,exist_ok=True)
        self.jobs={};self.lock=threading.Lock();self.executor=ThreadPoolExecutor(max_workers=1)
    def create(self,payload,filename):
        with self.lock:
            if sum(j['status'] in ['queued','running'] for j in self.jobs.values())>=2:
                raise ValueError('Уже выполняются две проверки. Дождитесь завершения одной из них.')
            completed=[k for k,j in self.jobs.items() if j['status'] in ['done','error']]
            while len(self.jobs)>=8 and completed:
                key=completed.pop(0);self.jobs.pop(key);shutil.rmtree(self.runs/key,ignore_errors=True)
            jobid=secrets.token_hex(16);folder=self.runs/jobid;folder.mkdir()
            path=folder/'inventory.xlsx';path.write_bytes(payload)
            self.jobs[jobid]=dict(id=jobid,filename=filename,status='queued',progress=1,message='Книга в очереди на проверку',created=time.time(),folder=folder,result=None)
        self.executor.submit(self.execute,jobid)
        return jobid
    def execute(self,jobid):
        job=self.jobs[jobid]
        def progress(value,message):
            with self.lock:job.update(status='running',progress=value,message=message)
        try:
            progress(3,'Открываем Excel-книгу…')
            result=self.engine.analyze(job['folder']/'inventory.xlsx',job['folder']/'report',progress)
            with ZipFile(job['folder']/'report.zip','w',ZIP_DEFLATED) as archive:
                for f in (job['folder']/'report').iterdir():archive.write(f,f.name)
            with self.lock:job.update(status='done',progress=100,message='Проверка завершена',result=result,finished=time.time())
        except Exception as exc:
            traceback.print_exc()
            with self.lock:job.update(status='error',message=str(exc) if isinstance(exc,ValueError) else 'Не удалось обработать книгу. Подробности записаны в терминале сервера.',finished=time.time())
    def public(self,jobid):
        with self.lock:
            job=self.jobs.get(jobid)
            if job is None:raise KeyError('Проверка не найдена. Загрузите книгу заново.')
            data={k:job[k] for k in ['id','filename','status','progress','message','created']}
            if job['result'] is not None:data['summary']=job['result']['summary']
            return data

def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        server_version='LesControl/1.0'
        def log_message(self,fmt,*args):print(fmt%args,flush=True)
        def send(self,status,data,content_type='application/json; charset=utf-8',filename=None):
            payload=json.dumps(data,ensure_ascii=False,allow_nan=False).encode() if isinstance(data,(dict,list)) else data
            self.send_response(status);self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(payload)));self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Cache-Control','no-store')
            if filename:self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
            self.end_headers()
            try:self.wfile.write(payload)
            except (BrokenPipeError,ConnectionResetError):pass
        def do_GET(self):
            parsed=urlparse(self.path);route=parsed.path;query=parse_qs(parsed.query)
            try:
                if route=='/api/health':
                    return self.send(200,dict(status='ok',models=8,upload_limit_mb=64,format='xlsx',policy=store.engine.policy))
                if route=='/api/model-metrics':
                    path=store.engine.directory.parent/'results/summary.json'
                    if not path.exists():return self.send(200,dict(available=False))
                    s=json.loads(path.read_text());return self.send(200,dict(available=True,regression=s['regression_clean_test_metrics'],detection=s.get('recall90_detection_metrics',s['detection_metrics']) if store.engine.policy=='recall90' else s['detection_metrics'],scope=s.get('metrics_scope_ru','Сравнение на общих контрольных кварталах.')+' Режим порога: '+store.engine.policy+'. Precision >=90% — цель валидации для recall90, не гарантия на новой книге.'))
                match=re.fullmatch(r'/api/jobs/([a-f0-9]{32})(?:/(results|stand|download))?',route)
                if match:
                    jobid,action=match.groups();public=store.public(jobid)
                    if action is None:return self.send(200,public)
                    job=store.jobs[jobid]
                    if public['status']!='done':return self.send(409,dict(error='Результаты ещё не готовы.'))
                    result=job['result']
                    if action=='download':
                        kind=query.get('kind',['report'])[0]
                        files={'report':job['folder']/'report.zip',**{k:job['folder']/'report'/f'{k}.csv' for k in ['issues','recommendations','ranking']}}
                        if kind not in files:raise ValueError('Неизвестный тип отчёта.')
                        f=files[kind];return self.send(200,f.read_bytes(),'application/zip' if kind=='report' else 'text/csv; charset=utf-8',f.name)
                    if action=='stand':
                        key=query.get('id',[''])[0]
                        parent=result['frames']['stand'];parent=parent[parent.stand.eq(key)]
                        if parent.empty:return self.send(404,dict(error='Выдел не найден.'))
                        return self.send(200,dict(stand=records(parent)[0],species=records(result['sp'][result['sp'].stand.eq(key)]),
                            undergrowth=records(result['frames']['undergrowth'][result['frames']['undergrowth'].stand.eq(key)]),
                            recommendations=records(result['recommendations'][result['recommendations'].stand.eq(key)])))
                    kind=query.get('kind',['issues'])[0]
                    if kind not in ['issues','recommendations','ranking']:raise ValueError('Неизвестная таблица.')
                    frame=result[kind]
                    if kind=='ranking' and query.get('flagged',['1'])[0]=='1':frame=frame[frame.review]
                    search=query.get('q',[''])[0].strip()[:100]
                    if search:
                        mask=pd.Series(False,index=frame.index)
                        for col in ['stand','species','field','target','code','reason','status']:
                            if col in frame:mask|=frame[col].astype(str).str.contains(search,case=False,regex=False)
                        frame=frame[mask]
                    severity=query.get('severity',[''])[0]
                    if severity and 'severity' in frame:frame=frame[frame.severity.eq(severity)]
                    page=max(1,int(query.get('page',['1'])[0]));size=50;start=(page-1)*size
                    return self.send(200,dict(total=len(frame),page=page,page_size=size,rows=records(frame.iloc[start:start+size])))
                if route=='/':f=ROOT/'web/index.html'
                elif route in ['/app.js','/style.css']:f=ROOT/'web'/route.lstrip('/')
                elif re.fullmatch(r'/plots/[a-z0-9_]+\.png',route):f=store.engine.directory.parent/'plots'/route.rsplit('/',1)[1]
                else:return self.send(404,dict(error='Страница не найдена.'))
                if not f.exists():return self.send(404,dict(error='Файл не найден.'))
                types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.png':'image/png'}
                return self.send(200,f.read_bytes(),types.get(f.suffix,'application/octet-stream'))
            except KeyError as exc:self.send(404,dict(error=str(exc).strip("'")))
            except (ValueError,TypeError) as exc:self.send(400,dict(error=str(exc)))
            except Exception:
                traceback.print_exc();self.send(500,dict(error='Ошибка сервера. Подробности в терминале.'))
        def do_POST(self):
            try:
                origin=self.headers.get('Origin')
                if origin and urlparse(origin).netloc!=self.headers.get('Host'):
                    return self.send(403,dict(error='Запрос должен выполняться из интерфейса этого сайта.'))
                if urlparse(self.path).path!='/api/jobs':return self.send(404,dict(error='Маршрут не найден.'))
                filename=parse_qs(urlparse(self.path).query).get('filename',['inventory.xlsx'])[0][:180]
                if not filename.lower().endswith('.xlsx'):raise ValueError('Выберите один файл Excel в формате .xlsx.')
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=MAX_UPLOAD:return self.send(413,dict(error='Размер книги должен быть от 1 байта до 64 МБ.'))
                self.connection.settimeout(120)
                payload=self.rfile.read(length)
                if len(payload)!=length:raise ValueError('Загрузка прервана. Выберите файл повторно.')
                jobid=store.create(payload,filename);self.send(202,store.public(jobid))
            except (ValueError,TypeError) as exc:self.send(400,dict(error=str(exc)))
            except Exception:
                traceback.print_exc();self.send(500,dict(error='Не удалось загрузить файл. Повторите попытку.'))
    return Handler

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8000);p.add_argument('--host',default='127.0.0.1');p.add_argument('--models');p.add_argument('--policy',choices=['v2','recall90']);p.add_argument('--runs',default=str(ROOT/'.web_runs'));a=p.parse_args()
    print('Загружаем восемь обученных моделей…',flush=True)
    store=JobStore(InventoryEngine(a.models,a.policy),a.runs);server=ThreadingHTTPServer((a.host,a.port),make_handler(store))
    print(f'ЛесКонтроль готов: http://{a.host}:{a.port}\nОстановка: Ctrl+C',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:print('\nСервер остановлен.')
    finally:server.server_close();store.executor.shutdown(wait=True)

if __name__=='__main__':main()
