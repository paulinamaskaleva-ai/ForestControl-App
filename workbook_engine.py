"""Analyze a workbook with saved models and a shared context for the upload."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, BadZipFile
import joblib
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from forest_model import (MAP,NUM,TASKS,normalize,prepare,audit,recommend,feature_frame)
from expert_rules import hierarchy_checks,age_group_checks

ROOT=Path(__file__).resolve().parent
REQUIRED={'stand':{'stand','area','total_stock'},
          'species':{'stand','layer','species','age','height','diameter'},
          'undergrowth':{'stand','species','height','age','density'}}
TITLES={'stand':'Выдел','species':'Ярус','undergrowth':'Подрост'}
OPTIONAL={'stand':['region','quarter','local_id','bonitet','forest_type','site','land','land_kind','nonforest_kind'],
          'species':['region','quarter','local_id','species_name','dominant','share','species_stock',
                     'stock','fullness','layer_height','layer_height_shrub','composition','age_group'],
          'undergrowth':['region','quarter','local_id','species_name','dominant','share','composition']}
MAX_UPLOAD=64*1024*1024

def records(df):
    # pandas handles NaN, numpy scalar types and timestamps as JSON null/scalars.
    return json.loads(df.to_json(orient='records',force_ascii=False,date_format='iso'))

def read_inventory(path,progress=lambda *args:None):
    path=Path(path)
    if path.stat().st_size>MAX_UPLOAD:raise ValueError('Файл превышает 64 МБ.')
    try:
        with ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist())>512*1024*1024:
                raise ValueError('Слишком большой объём распакованных данных Excel.')
            if len(z.infolist())>20000:raise ValueError('Слишком сложная структура книги Excel.')
    except BadZipFile as exc:raise ValueError('Не удалось прочитать Excel. Нужен файл .xlsx, а не переименованный CSV.') from exc
    book=load_workbook(path,read_only=True,data_only=True,keep_links=False)
    frames={};manifest=[];warnings=[];total=0
    try:
        for sheet in book:
            sheet.reset_dimensions()
            iterator=sheet.iter_rows(values_only=True);header=None;header_row=0
            for line,row in enumerate(iterator,1):
                if line>10:break
                names=[str(v).strip().lstrip('\ufeff') if v is not None else '' for v in row]
                canonical={MAP.get(v,v) for v in names}
                if 'stand' in canonical:
                    header=names;header_row=line;break
            if header is None:continue
            canonical={MAP.get(v,v) for v in header}
            candidates=[k for k,required in REQUIRED.items() if required<=canonical]
            if len(candidates)!=1:
                # Give useful missing-column errors for recognisable sheet names.
                label=sheet.title.lower().replace(' ','')
                kind=next((k for k,word in [('stand','выдел'),('species','ярус'),('undergrowth','подрост')] if word in label),None)
                if label in ['общие','stand']:kind='stand'
                if kind:
                    missing=sorted(REQUIRED[kind]-canonical)
                    raise ValueError(f'Лист «{sheet.title}»: отсутствуют столбцы {", ".join(missing)}. Названия можно сверить в инструкции.')
                continue
            kind=candidates[0]
            if kind in frames:raise ValueError(f'Найдено несколько листов типа «{TITLES[kind]}». Оставьте один лист для каждого типа.')
            progress(8+len(frames)*7,f'Читаем лист «{sheet.title}»…')
            data=[];source_rows=[]
            for line,row in enumerate(iterator,header_row+1):
                if len(row)>256:raise ValueError(f'Лист «{sheet.title}» содержит больше 256 столбцов.')
                if not any(v is not None and str(v).strip()!='' for v in row):continue
                total+=1
                if total>350000:raise ValueError('В книге больше 350 000 непустых строк. Разделите её на несколько книг по кварталам.')
                if any(isinstance(v,str) and len(v)>10000 for v in row):raise ValueError('Слишком длинное содержимое ячейки.')
                data.append(list(row[:len(header)])+[None]*max(0,len(header)-len(row)))
                source_rows.append(line)
            raw=pd.DataFrame(data,columns=header,dtype=object)
            # Remove nameless empty trailing Excel columns without discarding real fields.
            raw=raw.loc[:,[bool(c) for c in raw.columns]]
            d=normalize(raw)
            if d.columns.duplicated().any():raise ValueError(f'Лист «{sheet.title}»: несколько столбцов соответствуют одному полю. Удалите неоднозначные дубли.')
            missing=[c for c in OPTIONAL[kind] if c not in d]
            for c in missing:d[c]=np.nan
            if missing:warnings.append(f'«{sheet.title}»: нет необязательных столбцов ({", ".join(missing)}); часть проверок или прогнозов может быть недоступна.')
            d['source_row']=source_rows;d['dataset']='uploaded';d['source_sheet']=sheet.title
            for c in ['stand','quarter','region','layer','species']:
                if c in d:d[c]=d[c].map(lambda v:str(v).strip().removesuffix('.0') if pd.notna(v) else np.nan)
            if d.stand.isna().any():raise ValueError(f'Лист «{sheet.title}»: у {int(d.stand.isna().sum())} строк отсутствует регистрационный номер выдела. Он необходим для связи листов.')
            frames[kind]=d
            manifest.append(dict(kind=kind,sheet=sheet.title,rows=len(d),columns=len(raw.columns),preview=records(d.head(4))))
        missing=set(REQUIRED)-set(frames)
        if missing:raise ValueError('В книге не найдены листы: '+', '.join(TITLES[k] for k in sorted(missing))+'. Нужны три отдельных листа с заголовками в первых 10 строках.')
        if frames['stand'].empty or frames['species'].empty:raise ValueError('Листы выделов и ярусов не должны быть пустыми.')
        stand=frames['stand']
        if stand.stand.duplicated().any():
            ids=stand.loc[stand.stand.duplicated(False),'stand'].unique()[:4]
            raise ValueError('На листе выделов повторяются ключи: '+', '.join(ids)+'. Нужна одна запись на выдел.')
        parent=stand.set_index('stand')
        for kind in ['species','undergrowth']:
            d=frames[kind];orphan=~d.stand.isin(parent.index)
            if orphan.any():raise ValueError(f'«{TITLES[kind]}»: {int(orphan.sum())} строк ссылаются на отсутствующий выдел (например, {d.loc[orphan,"stand"].iloc[0]}). Загрузите согласованные листы.')
            for col in ['region','quarter']:
                inherited=d.stand.map(parent[col]);conflict=d[col].notna() & inherited.notna() & d[col].ne(inherited)
                if conflict.any():raise ValueError(f'«{TITLES[kind]}»: поле {col} противоречит родительскому выделу. Проверьте ключи и кварталы.')
                d[col]=d[col].fillna(inherited)
        # Parent context is authoritative; avoid pandas _x/_y columns on joining.
        context=['area','total_stock','bonitet','forest_type','site','land','land_kind']
        frames['species']=frames['species'].drop(columns=context,errors='ignore')
        return frames,manifest,warnings
    finally:book.close()

class InventoryEngine:
    """v2: four regressors, three supervised detectors, auxiliary IsolationForest."""
    def __init__(self,models=None,policy=None):
        from retrain_pipeline import TASKS,KINDS
        self.directory=Path(models or ROOT/'benchmark/models')
        self.models={target:joblib.load(self.directory/f'{target}.joblib') for target in TASKS}
        self.detectors={kind:joblib.load(self.directory/f'detector_{kind}.joblib') for kind in KINDS}
        if policy is None:
            supports_recall = all('recall90' in b.get('threshold_policies', {}) for b in self.detectors.values())
            policy = 'recall90' if supports_recall else 'v2'
        self.policy = policy
        for bundle in self.detectors.values():
            if policy!='v2':
                if policy not in bundle.get('threshold_policies',{}):raise ValueError('Выбранный режим порога недоступен для этого набора моделей.')
                bundle['threshold']=bundle['threshold_policies'][policy]
        self.isolation=joblib.load(self.directory/'isolation.joblib')

    def analyze(self,path,out,progress=lambda *args:None):
        from retrain_pipeline import enrich,detect,reg_predict,regression_features,REQUIRED_NUMS,KINDS
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        frames,manifest,warnings=read_inventory(path,progress)
        progress(32,'Готовим признаки ярусов с учётом состава…')
        sp,lay=enrich(frames['stand'],frames['species'])
        predictions = {
            target: reg_predict(bundle, lay if target == 'stock' else sp)
            for target, bundle in self.models.items()
        }
        decisions={};issues=[]
        for i,kind in enumerate(KINDS):
            progress(40+i*10,f'Классификатор: {TITLES[kind]}…')
            score,flag=detect(
                frames,kind,self.models,self.detectors,
                enriched=(sp,lay),predictions=predictions,
            )
            decisions[kind]=flag
            d=frames[kind]
            for pos in np.flatnonzero(flag):
                r=d.iloc[pos]
                issues.append(dict(dataset='uploaded',stand=r.stand,layer=r.get('layer'),species=r.get('species'),source_row=int(r.source_row),
                    source_sheet=r.source_sheet,level=kind,field='__record__',code='LEARNED_REVIEW_SIGNAL',severity='review',
                    observed=None,suggested=None,score=float(score[pos]),threshold=self.detectors[kind]['threshold'],
                    reason='Сочетание признаков похоже на синтетические искажения. Требуется проверка строки; конкретная ошибочная ячейка не установлена.',basis='supervised_synthetic_detector_v2'))
        issue_columns=['dataset','stand','layer','species','source_row','source_sheet','level','field','code','severity','observed','suggested','score','threshold','reason','basis']
        issues=pd.DataFrame(issues,columns=issue_columns)
        progress(72,'Рассчитываем численные предложения и интервалы…')
        rec=[]
        flagged_sources=set(frames['species'].loc[decisions['species'],'source_row'])
        for target,b in self.models.items():
            d=lay if target=='stock' else sp
            pred=predictions[target];log=np.log1p(pred);lo=np.maximum(0,np.expm1(log-b['log_radius']));hi=np.expm1(log+b['log_radius'])
            x,_=regression_features(d,target);obs=d[target].to_numpy();missing=pd.isna(obs)
            sparse=x[REQUIRED_NUMS[target]].isna().mean(axis=1).gt(.5).to_numpy()
            support=d.species.map(b['species_support']).fillna(0).to_numpy();enough=(support>=50)&~sparse
            if target=='stock':enough &= x.fullness.notna().to_numpy() & x.height.notna().to_numpy()
            eligible_flag=d.source_row.isin(flagged_sources).to_numpy()
            outside=(obs<lo)|(obs>hi)
            for pos in np.flatnonzero(missing|(outside&eligible_flag)):
                r=d.iloc[pos];ok=bool(enough[pos]);status='missing_proposal' if missing[pos] else 'statistical_suspicion'
                if not ok:status='insufficient_support'
                rec.append(dict(dataset='uploaded',stand=r.stand,layer=r.layer,species=r.species,source_row=int(r.source_row),
                    target=target,observed=None if missing[pos] else float(obs[pos]),prediction=float(pred[pos]) if ok else None,
                    lower=float(lo[pos]) if ok else None,upper=float(hi[pos]) if ok else None,status=status,
                    note='Предложение регрессии; не доказательство ошибки. Исходные данные сохранены.'))
        rec=pd.DataFrame(rec,columns=['dataset','stand','layer','species','source_row','target','observed','prediction','lower','upper','status','note'])
        progress(83,'Вспомогательное ранжирование необычных сочетаний…')
        b=self.isolation;x=feature_frame(sp,b['features']);eligible=x[['age','height','diameter']].notna().all(axis=1)
        ranking=sp.loc[eligible,['dataset','stand','layer','species','source_row']].copy()
        ranking['anomaly_score']=-b['model'].score_samples(x.loc[eligible]) if eligible.any() else pd.Series(dtype=float)
        ranking['review']=ranking.anomaly_score>b['cutoff'];ranking=ranking.sort_values('anomaly_score',ascending=False)
        # Historical heuristics are exported as notes; they never force the classifier decision.
        progress(90,'Сохраняем объяснения и отчёты…')
        audit_notes=pd.concat([audit(frames['stand'],sp,lay,frames['undergrowth']),
            hierarchy_checks(frames['stand'],sp,lay,frames['undergrowth'])],ignore_index=True)
        affected=set(issues.stand.dropna())
        stats=dict(stands=len(frames['stand']),layers=len(lay),species_rows=len(sp),undergrowth_rows=len(frames['undergrowth']),
            rule_events=len(issues),rule_errors=0,detector_signals=len(issues),audit_notes=len(audit_notes),
            proposals=int(rec.status.eq('missing_proposal').sum()),statistical_suspicions=int(rec.status.eq('statistical_suspicion').sum()),
            insufficient_support=int(rec.status.eq('insufficient_support').sum()),isolation_flagged=int(ranking.review.sum()),
            isolation_eligible=len(ranking),affected_stands=len(affected))
        summary=dict(version='2.0',threshold_policy=self.policy,stats=stats,sheets=manifest,warnings=warnings,source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            models_retrained=False,source_modified=False,
            note='Основной список формируют три обученных детектора. Audit_notes и IsolationForest — отдельные сигналы. Precision/Recall новой загрузки без истинных меток неизвестны.')
        for name,d in [('issues',issues),('recommendations',rec),('ranking',ranking),('audit_notes',audit_notes)]:
            export=d.copy()
            for c in export.select_dtypes(include='object'):
                export[c]=export[c].map(lambda v:"'"+v if isinstance(v,str) and v.startswith(('=','+','@')) else v)
            export.to_csv(out/f'{name}.csv',index=False,encoding='utf-8-sig')
        (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        return dict(summary=summary,frames=frames,sp=sp,layers=lay,issues=issues,recommendations=rec,ranking=ranking)
