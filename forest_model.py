"""Forest inventory audit. No source values are overwritten. Python 3.11+."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from expert_rules import hierarchy_checks, age_group_checks, evaluate_labels

SEED = 42
MAP = {
 'Код региона':'region', 'Регистрационный номер квартала':'quarter',
 'Регистрационный номер выдела':'stand', 'Лесоустроительный номер выдела':'local_id',
 'Номер лесного яруса':'layer', 'Является ли ярус основным':'main',
 'Состав лесного насаждения':'composition',
 'Средняя высота яруса лесного насаждения в метрах':'layer_height',
 'Средняя высота яруса лесного насаждения в метрах.1':'layer_height_shrub',
 'Средний запас древесины лесного насаждения на 1 гектар':'stock',
 'Полнота яруса':'fullness', 'Код древесной породы':'species',
 'Наименование древесной породы либо кустарниковой породы':'species_name',
 'Является ли преобладающей древесной породой':'dominant',
 'Доля участия древесной породы в составе яруса лесного насаждения в долях единицы':'share',
 'Возраст древесной породы (лет)':'age',
 'Высота древесной породы в метрах с округлением до 1 метра':'height',
 'Средний диаметр ствола в сантиметрах с округлением до 1 сантиметра':'diameter',
 'Запас древесины составляющих древесных пород на 1 гектар':'species_stock',
 'Площадь выдела':'area', 'Общий запас лесных насаждений':'total_stock',
 'Класс бонитета':'bonitet', 'Наименование типа леса':'forest_type',
 'Наименование типа лесорастительных условий':'site',
 'Наименование типа земель':'land', 'Наименование вида лесных земель':'land_kind',
 'Наименование вида нелесных земель':'nonforest_kind',
 'Код преобладающей породы':'stand_species', 'Код типа земель':'land_code',
 'Наименование группы возраста лесного насаждения':'age_group',
 'Код породы подроста':'species', 'Наименование породы подроста':'species_name',
 'Доля участия породы подроста':'share', 'Состав подроста (формула состава)':'composition',
 'Средняя высота подроста в метрах':'height', 'Средний возраст лет':'age',
 'Количество подроста на гектар':'density',
 'Преобладающая древесная порода подроста':'dominant',
}
NUM = ['layer_height','layer_height_shrub','stock','fullness','share','age','height','diameter',
       'species_stock','area','total_stock','density']
# Screening thresholds are broad engineering assumptions, NOT legal/forestry norms.
LIMITS = {'age':(0,1000),'height':(0,100),'diameter':(0,300),
          'layer_height':(0,100),'fullness':(0,2),'stock':(0,2000)}
CAT = ['region','species','bonitet','site','forest_type','layer']
TASKS = {'age':['height','diameter','fullness','share'],
         'height':['age','diameter','fullness','share'],
         'diameter':['age','height','fullness','share'],
         'stock':['age','height','diameter','fullness','share','species_count']}
SPECIES_TOKEN = {'Береза':'Б','Осина':'ОС','Сосна':'С','Ель':'Е',
                 'Ольха серая (белая)':'ОЛС','Ольха черная':'ОЛЧ'}

def number(s):
    return pd.to_numeric(s.astype(str).str.replace('\u00a0','',regex=False)
        .str.replace(' ','',regex=False).str.replace(',','.',regex=False), errors='coerce')

def normalize(df):
    d=df.copy()
    # Duplicate headers retained with .1, .2 suffixes, never silently merged.
    seen={}; names=[]
    for c in d.columns:
        c=str(c); n=seen.get(c,0);seen[c]=n+1
        names.append(c if not n else f'{c}.{n}')
    d.columns=names
    d=d.replace({'[NULL]':np.nan,'NULL':np.nan,'':np.nan})
    d=d.rename(columns=MAP)
    for c in NUM:
        if c in d: d[c]=number(d[c])
    for c in ['region','species','stand_species','bonitet','layer','local_id','land_code']:
        if c in d:
            d[c]=d[c].map(lambda v: str(v).removesuffix('.0') if pd.notna(v) else np.nan)
    return d

def load_inputs(folder):
    p=Path(folder); frames={}; manifest=[]
    for kind,word in [('stand','выдел'),('species','ярус'),('undergrowth','подрост')]:
        files=list(p.glob(f'*({word})*.csv'))
        if len(files)!=1: raise ValueError(
            f'Expected one CSV for {word}, found {len(files)}. '
            f'Папка: {p.resolve()}. Нужен ровно один файл *({word})*.csv непосредственно в ней. '
            f'Найденные CSV: {[f.name for f in p.glob("*.csv")]}. Исходные CSV не входят в архив кода.')
        f=files[0];raw=pd.read_csv(f,sep=';',encoding='cp1251',dtype=str)
        d=normalize(raw);d['source_row']=np.arange(len(d))+2;d['dataset']='main'
        frames[kind]=d
        manifest.append({'file':f.name,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
                         'rows':len(d),'columns':len(raw.columns)})
    # Main XLSX is an alternative representation, not extra training observations.
    # Small workbook has only local stand numbers: its namespace stays separate.
    small=[f for f in p.glob('*.xlsx') if f.stat().st_size<100000]
    if len(small)==1:
        import openpyxl
        w=openpyxl.load_workbook(small[0],read_only=True,data_only=True)
        for kind,sheet in [('stand','Общие'),('species','Ярус насаждения'),('undergrowth','Подрост')]:
            s=w[sheet];s.reset_dimensions() # Excel erroneously reports 1,048,576 rows.
            rows=list(s.values);raw=pd.DataFrame(rows[1:],columns=rows[0]);raw['source_row']=np.arange(len(raw))+2
            d=normalize(raw);d=d[d['local_id'].notna()].copy() # excludes footer totals
            d['dataset']='example';d['stand']='example:'+d['local_id'];d['quarter']='EXAMPLE_UNKNOWN'
            d['region']=np.nan
            frames['example_'+kind]=d
        w.close()
        manifest.append({'file':small[0].name,'sha256':hashlib.sha256(small[0].read_bytes()).hexdigest(),
                         'note':'Independent example. No labels or geographic identifiers supplied.'})
    return frames,manifest

def composition_parts(value):
    """Parse main coefficients; + trace species are not assigned coefficients."""
    if pd.isna(value): return None
    base=re.split(r'[+＋]',str(value).upper().replace(' ',''))[0]
    tokens=re.findall(r'(\d+(?:[.,]\d+)?)([А-ЯЁA-Z]+)',base)
    if not tokens or ''.join(a+b for a,b in tokens)!=base: return None
    return [(float(a.replace(',','.')),b) for a,b in tokens]

def prepare(stands,species):
    if stands['stand'].duplicated().any(): raise ValueError('Duplicate stand keys: cannot safely join')
    context=['stand','area','total_stock','bonitet','forest_type','site','land','land_kind']
    sp=species.merge(stands[[c for c in context if c in stands]],on='stand',how='left',validate='many_to_one')
    for c in CAT+NUM:
        if c not in sp:sp[c]=np.nan
    # Keep a representative whole row; groupby.first would mix different species.
    rank=sp['dominant'].eq('Y').astype(int)*100+sp['share'].fillna(-1)
    layers=sp.assign(_rank=rank).sort_values('_rank',ascending=False,kind='stable').drop_duplicates(['stand','layer']).drop(columns='_rank')
    count=sp.groupby(['stand','layer'],dropna=False).size().rename('species_count')
    layers=layers.merge(count,on=['stand','layer'],how='left',validate='one_to_one')
    return sp,layers

def audit(stands,sp,layers,under):
    out=[]
    def add(row,level,field,code,old,reason,suggestion=None,severity='review'):
        out.append(dict(dataset=row.get('dataset'),stand=row.get('stand'),layer=row.get('layer'),
          species=row.get('species'),source_row=row.get('source_row'),level=level,field=field,
          code=code,severity=severity,observed=old,suggested=suggestion,reason=reason))
    for c in ['area','total_stock']:
        for _,r in stands[stands[c].lt(0) | (stands[c].eq(0) if c=='area' else False)].iterrows():
            add(r,'stand',c,'INVALID_SIGN',r[c],'Площадь должна быть положительной; запас — неотрицательным.',severity='error')
    for _,r in stands[stands['area'].isna()].iterrows():
        add(r,'stand','area','MISSING_AREA',None,'Площадь отсутствует; пересчёт общего запаса недоступен.')
    for c in ['age','height','diameter','share','species_stock']:
        for _,r in sp[sp[c].lt(0)].iterrows():add(r,'species',c,'NEGATIVE_VALUE',r[c],'Отрицательное физическое значение.',severity='error')
    for c in ['age','height','diameter']:
        for _,r in sp[sp[c].gt(LIMITS[c][1])].iterrows():
            add(r,'species',c,'EXTREME_VALUE',r[c],'Превышен настраиваемый порог первичного отбора; это не нормативный предел.')
    for c in ['stock','fullness','layer_height']:
        for _,r in layers[(layers[c]<0)|(layers[c]>LIMITS[c][1])].iterrows():
            add(r,'layer',c,'EXTREME_VALUE',r[c],'Выход за инженерный диапазон первичного контроля.')
    for keys,g in sp.groupby(['stand','layer'],dropna=False,sort=False):
        r=g.iloc[0]
        for c in ['stock','fullness','layer_height','composition']:
            if g[c].nunique(dropna=True)>1:
                add(r,'layer',c,'INCONSISTENT_REPEATED_FIELD',str(g[c].dropna().unique().tolist()),'Разные значения общего поля внутри одного яруса.')
        if g.duplicated(subset=['species','age','height','diameter','share','composition']).any():
            add(r,'layer','species','POSSIBLE_DUPLICATE',len(g),'Повтор породной записи. До проверки дублей сумма состава неоднозначна.')
        parts=composition_parts(r['composition'])
        if pd.notna(r['composition']) and parts is None:
            add(r,'layer','composition','COMPOSITION_UNPARSED',r['composition'],'Формула не разобрана; автоматическое восстановление отключено.')
        if parts and not np.isclose(sum(v for v,_ in parts),10):
            add(r,'layer','composition','FORMULA_SUM_NOT_10',r['composition'],'Сумма коэффициентов основной части формулы не равна 10.',severity='error')
        if parts:
            sh=g['share'].dropna()
            # Trace species may have absent coefficients: missing != zero globally.
            if len(sh) and not np.isclose(sh.sum(),10):
                add(r,'layer','share','SHARE_SUM_NOT_10',float(sh.sum()),'Сумма указанных долей не равна 10; проверить пропуски и дубли.',severity='review')
            if len(sh) and not np.isclose(sh.sum(),sum(v for v,_ in parts)):
                add(r,'layer','composition','FORMULA_SHARE_CONFLICT',r['composition'],'Сумма коэффициентов формулы отличается от суммы записанных долей.')
            stated={}
            for value,token in parts:stated[token]=stated.get(token,0)+value
            known=g['species_name'].map(SPECIES_TOKEN)
            for token in known.dropna().unique():
                rows=g.loc[known.eq(token)]
                if rows['share'].notna().all() and not np.isclose(rows['share'].sum(),stated.get(token,0)):
                    add(r,'layer','composition','FORMULA_SPECIES_CONFLICT',r['composition'],
                        f'Для {token} формула задаёт {stated.get(token,0):g}, строки пород — {rows["share"].sum():g}. Проверить коды, состав и дубли.')
        if g['dominant'].eq('Y').sum()!=1:
            add(r,'layer','dominant','DOMINANT_FLAG_REVIEW',int(g['dominant'].eq('Y').sum()),'В ярусе отмечено не ровно одно преобладание; требуется уточнить семантику флага.')
        for _,v in g[g['dominant'].eq('Y') & g['share'].lt(g['share'].max())].iterrows():
            add(v,'species','dominant','DOMINANT_SHARE_CONFLICT',v['share'],'Преобладающая порода имеет меньшую долю, чем другая порода.')
        for c in ['stock','fullness','layer_height']:
            absent=g[c].isna().all()
            if c=='layer_height':absent=absent and g['layer_height_shrub'].isna().all()
            if absent:add(r,'layer',c,'MISSING_LAYER_FIELD',None,'Поле отсутствует во всех строках яруса; для высоты проверены оба типа.')
    # Never sum repeated layer stock across species, and never treat a missing layer as zero.
    sums=layers.groupby('stand')['stock'].agg(['sum','count','size'])
    for _,r in stands.iterrows():
        if r['stand'] not in sums.index:continue
        s=sums.loc[r['stand']]
        if s['count']!=s['size'] or pd.isna(r['area']) or r['area']<=0:continue
        expected=r['area']*s['sum'];actual=r['total_stock']
        if pd.isna(actual):
            add(r,'stand','total_stock','MISSING_TOTAL_STOCK',None,'Оценка по площади и сумме запасов ярусов; единицы требуют подтверждения.',expected)
            continue
        tolerance=max(10,0.05*abs(expected),0.05*abs(s['sum']))
        if abs(actual-expected)>tolerance:
            code='TOTAL_LAYER_STOCK_CONFLICT';suggestion=None
            for factor in [0.001,0.01,0.1,10,100,1000]:
                if actual>0 and abs(actual*factor-expected)<=tolerance:
                    code='POSSIBLE_UNIT_SCALE';suggestion=f'Гипотеза: total_stock × {factor:g}';break
            add(r,'stand','total_stock',code,actual,
                f'Площадь × сумма запасов ярусов = {expected:.3f}; допуск {tolerance:.3f}. Проверить обе стороны равенства.',suggestion)
    for _,r in sp[~sp['stand'].isin(stands['stand'])].iterrows():
        add(r,'species','stand','ORPHAN_REFERENCE',r['stand'],'Нет родительского выдела.',severity='error')
    if under is not None:
        for stand,g in under.groupby('stand',sort=False):
            r=g.iloc[0];parts=composition_parts(r['composition'])
            if parts and not np.isclose(sum(v for v,_ in parts),10):
                add(r,'undergrowth','composition','FORMULA_SUM_NOT_10',r['composition'],'Сумма основной части состава подроста не равна 10.',severity='error')
            if g['share'].notna().any() and not np.isclose(g['share'].sum(),10):
                add(r,'undergrowth','share','SHARE_SUM_NOT_10',float(g['share'].sum()),'Сумма указанных долей подроста не равна 10.')
        for c in ['age','height','density']:
            for _,r in under[under[c].lt(0)].iterrows():add(r,'undergrowth',c,'NEGATIVE_VALUE',r[c],'Отрицательное значение.',severity='error')
        for _,r in under[~under['stand'].isin(stands['stand'])].iterrows():
            add(r,'undergrowth','stand','ORPHAN_REFERENCE',r['stand'],'Нет родительского выдела.',severity='error')
    return pd.DataFrame(out)

def feature_frame(df,nums):
    x=df.reindex(columns=CAT+nums).copy()
    for c in CAT:x[c]=x[c].fillna('__MISSING__').astype(str)
    for c in nums:
        x[c]=pd.to_numeric(x[c],errors='coerce')
        if c in LIMITS:x.loc[~x[c].between(*LIMITS[c]),c]=np.nan
        if c=='share':x.loc[~x[c].between(0,10),c]=np.nan
    return x

def eligible_training_frame(sp,layers,target):
    d=(layers if target=='stock' else sp).copy()
    # Exclude impossible/conflicting inputs, without claiming the rest are verified truth.
    ok=d[target].gt(0)&d[target].le(LIMITS[target][1])&d['species'].notna()
    for c in ['age','height','diameter','fullness']:
        if c in d:ok &= d[c].isna()|d[c].between(*LIMITS[c])
    ok &= d['share'].isna()|d['share'].between(0,10)
    if target=='stock':
        tot=layers.groupby('stand')['stock'].sum(min_count=1)
        est=d['area']*d['stand'].map(tot)
        ok &= d['total_stock'].gt(0)&((est-d['total_stock']).abs()<=np.maximum(10,0.15*est.abs()))
    # Organizer clarification: identical species rows alone do not establish a
    # complete duplicate hierarchy. Keep them; do not collapse by partial fields.
    return d.loc[ok].reset_index(drop=True)

def fit_models(sp,layers,out,partition_map=None):
    models={};metrics=[]
    for target,nums in TASKS.items():
        d=eligible_training_frame(sp,layers,target)
        x=feature_frame(d,nums);y=np.log1p(d[target].to_numpy())
        if partition_map is None:
            splitter=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED)
            trcal,te=next(splitter.split(x,groups=d['quarter']))
            tr0,ca0=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=SEED+1).split(x.iloc[trcal],groups=d.iloc[trcal]['quarter']))
            tr=trcal[tr0];ca=trcal[ca0]
        else:
            part=d['quarter'].astype(str).map(partition_map)
            if part.isna().any():raise ValueError('Unassigned quarter in benchmark')
            tr,ca,te=[np.flatnonzero(part.eq(p)) for p in ['train','calibration','test']]
            if min(len(tr),len(ca),len(te))==0:raise ValueError(f'Empty split for {target}')
        assert not set(d.iloc[tr]['quarter']) & set(d.iloc[te]['quarter'])
        assert not set(d.iloc[ca]['quarter']) & set(d.iloc[te]['quarter'])
        assert not set(d.iloc[tr]['quarter']) & set(d.iloc[ca]['quarter'])
        enc=ColumnTransformer([('cat',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=np.nan,
            max_categories=100),CAT),('num','passthrough',nums)],sparse_threshold=0)
        model=make_pipeline(enc,HistGradientBoostingRegressor(loss='absolute_error',max_iter=140,
           max_leaf_nodes=23,l2_regularization=5,learning_rate=.08,min_samples_leaf=40,
           categorical_features=list(range(len(CAT))),early_stopping=False,random_state=SEED))
        model.fit(x.iloc[tr],y[tr])
        cal_pred=model.predict(x.iloc[ca]);resid=np.abs(y[ca]-cal_pred)
        # Split conformal calibration; held-out test is never used for threshold fitting.
        q=float(np.quantile(resid,min(1,np.ceil((len(ca)+1)*.9)/len(ca)),method='higher'))
        predlog=model.predict(x.iloc[te]);pred=np.expm1(predlog);lo=np.maximum(0,np.expm1(predlog-q));hi=np.expm1(predlog+q)
        baseline=float(d.iloc[tr][target].median())
        met=dict(target=target,train=len(tr),calibration=len(ca),test=len(te),
            mae=float(mean_absolute_error(d.iloc[te][target],pred)),
            median_baseline_mae=float(np.mean(abs(d.iloc[te][target]-baseline))),
            interval_coverage=float(np.mean((d.iloc[te][target]>=lo)&(d.iloc[te][target]<=hi))),
            mean_interval_width=float(np.mean(hi-lo)),calibration_log_radius=q,
            train_quarters=int(d.iloc[tr]['quarter'].nunique()),test_quarters=int(d.iloc[te]['quarter'].nunique()))
        # Calibration subgroup failures are visible, not hidden behind aggregate accuracy.
        test=pd.DataFrame({'species':d.iloc[te]['species'].to_numpy(),'actual':d.iloc[te][target].to_numpy(),
                           'prediction':pred,'lower':lo,'upper':hi})
        test.to_csv(out/'results'/f'test_{target}.csv',index=False,encoding='utf-8-sig')
        support=d.iloc[tr]['species'].value_counts().to_dict()
        regions=set(d.iloc[tr]['region'].dropna()); splits={str(qtr):part for part,idx in [('train',tr),('calibration',ca),('test',te)] for qtr in d.iloc[idx]['quarter'].unique()}
        bundle=dict(model=model,target=target,numeric_features=nums,log_radius=q,species_support=support,
                    seen_regions=regions,splits=splits,metrics=met)
        joblib.dump(bundle,out/'models'/f'{target}.joblib',compress=3)
        models[target]=bundle;metrics.append(met);print(json.dumps(met,ensure_ascii=False),flush=True)
    return models,metrics

def recommend(models,sp,layers):
    records=[]
    for target,b in models.items():
        d=layers if target=='stock' else sp
        x=feature_frame(d,b['numeric_features']);p=b['model'].predict(x)
        lo=np.maximum(0,np.expm1(p-b['log_radius']));hi=np.expm1(p+b['log_radius']);mid=np.expm1(p)
        obs=d[target].to_numpy();support=d['species'].map(b['species_support']).fillna(0).to_numpy()
        valid=x[b['numeric_features']].notna().sum(axis=1).to_numpy()
        for j,(_,r) in enumerate(d.iterrows()):
            missing=pd.isna(obs[j]);outside=not missing and (obs[j]<lo[j] or obs[j]>hi[j])
            if not missing and not outside:continue
            enough=support[j]>=100 and valid[j]>=2
            if target=='stock':enough &= pd.notna(x.iloc[j]['fullness']) and pd.notna(x.iloc[j]['height'])
            if not enough and not missing:continue
            domain='known_region' if r.get('region') in b['seen_regions'] else 'unknown_region'
            status='missing_proposal' if missing else 'statistical_suspicion'
            if not enough:status='insufficient_support'
            records.append(dict(dataset=r['dataset'],stand=r['stand'],layer=r['layer'],species=r['species'],
                source_row=r['source_row'],target=target,status=status,observed=obs[j],
                prediction=mid[j] if enough else np.nan,lower=lo[j] if enough else np.nan,
                upper=hi[j] if enough else np.nan,training_species_rows=int(support[j]),domain=domain,
                evaluation_partition=b['splits'].get(str(r.get('quarter')),'external'),
                note='Интервал 90% номинально, проверен агрегированно; не вероятность ошибки. Регион примера неизвестен.'
                    if domain=='unknown_region' else 'Статистическая оценка; входные ошибки и сдвиг региона могут исказить результат.'))
    return pd.DataFrame(records)

def fit_isolation(sp,out,train=True,partition_map=None):
    nums=['age','height','diameter','fullness','share'];x=feature_frame(sp,nums)
    core=x[nums[:3]].notna().all(axis=1)
    d=sp.loc[core].copy();x=x.loc[core]
    if train and partition_map is not None:
        part=d['quarter'].astype(str).map(partition_map)
        if part.isna().any():raise ValueError('Unassigned quarter in benchmark')
        tr,ca,te=[np.flatnonzero(part.eq(p)) for p in ['train','calibration','test']]
        if min(len(tr),len(ca),len(te))==0:raise ValueError('Empty isolation split')
    elif train:
        trcal,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(x,groups=d['quarter']))
        tr0,ca0=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=SEED+1).split(x.iloc[trcal],groups=d.iloc[trcal]['quarter']))
        tr=trcal[tr0];ca=trcal[ca0]
    prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',max_categories=40),['species','region']),
                           ('num',SimpleImputer(strategy='median'),nums)])
    model=make_pipeline(prep,IsolationForest(n_estimators=160,max_samples=1024,contamination='auto',random_state=SEED,n_jobs=2))
    if train:
        model.fit(x.iloc[tr]);scores=-model.score_samples(x)
        cutoff=float(np.quantile(scores[ca],.995))
        splits={str(qtr):part for part,idx in [('train',tr),('calibration',ca),('test',te)] for qtr in d.iloc[idx]['quarter'].unique()}
        bundle=dict(model=model,cutoff=cutoff,features=nums,calibration_quantile=.995,splits=splits)
        joblib.dump(bundle,out/'models'/'isolation.joblib',compress=3)
    else:
        bundle=joblib.load(out/'models'/'isolation.joblib');model=bundle['model'];cutoff=bundle['cutoff']
        scores=-model.score_samples(x) if len(x) else np.array([])
    r=d[['dataset','stand','layer','species','source_row']].copy();r['anomaly_score']=scores
    r['review']=scores>cutoff
    r['partition']='external'
    if train:
        r['partition']='train';r.iloc[ca,r.columns.get_loc('partition')]='calibration';r.iloc[te,r.columns.get_loc('partition')]='test'
    r.sort_values('anomaly_score',ascending=False).to_csv(out/'results'/'multivariate_ranking.csv',index=False,encoding='utf-8-sig')
    return dict(eligible_rows=len(x),cutoff=cutoff,flagged_rows=int(r['review'].sum()),
                note='Unlabelled ranking only. 99.5th calibration percentile is a review budget, not a true anomaly rate.')

def growth_check(layers,path):
    """Exact context match; age interpolation only, no extrapolation or assumed fullness scaling."""
    ref=pd.read_csv(path,dtype={'region':str,'species':str,'bonitet':str,'layer':str})
    required=['region','species','bonitet','layer','fullness','age','height','diameter','stock','source']
    if not set(required)<=set(ref):raise ValueError('Invalid growth table schema')
    if ref.empty:return pd.DataFrame(),dict(status='not_available',reason='No verified growth tables supplied')
    if ref[required[:6]+['source']].isna().any().any():raise ValueError('Growth context/source must be complete')
    if ref.duplicated(required[:6]).any():raise ValueError('Ambiguous growth reference context+age')
    result=[];mixed_skipped=0
    for _,r in layers.iterrows():
        parts=composition_parts(r.get('composition'))
        pure=parts is not None and len(parts)==1 and np.isclose(parts[0][0],10) and not re.search(r'[+＋]',str(r.get('composition')))
        if not pure:
            mixed_skipped+=1;continue
        if pd.isna(r['age']) or pd.isna(r['fullness']):continue
        sub=ref.copy()
        for c in ['region','species','bonitet','layer']:sub=sub[sub[c].astype(str)==str(r[c])]
        sub=sub[np.isclose(sub['fullness'],r['fullness'])].sort_values('age')
        if len(sub)<2 or not sub['age'].min()<=r['age']<=sub['age'].max():continue
        for c in ['height','diameter','stock']:
            v=sub[['age',c]].dropna()
            if len(v)<2 or not v['age'].min()<=r['age']<=v['age'].max():continue
            expected=float(np.interp(r['age'],v['age'],v[c]))
            result.append(dict(stand=r['stand'],layer=r['layer'],species=r['species'],field=c,
                observed=r[c],reference=expected,source='; '.join(sub['source'].astype(str).unique()),
                note='Чистый состав без примеси; контекст и полнота совпали. Применимость таблицы и единицы подтверждаются экспертом.'))
    return pd.DataFrame(result),dict(status='reference_comparison',comparisons=len(result),
        mixed_or_unparsed_skipped=mixed_skipped,
        note='Only pure compositions without admixture are compared. Mixed stands are skipped, stock is not scaled automatically by fullness.')

def run(folder,out,train=True,growth=None,labels=None,age_rules=None):
    out=Path(out)
    for sub in ['models','results','reference']: (out/sub).mkdir(parents=True,exist_ok=True)
    frames,manifest=load_inputs(folder)
    sp,lay=prepare(frames['stand'],frames['species'])
    print(f'Prepared {len(frames["stand"])} stands, {len(lay)} layers, {len(sp)} species rows',flush=True)
    issues=audit(frames['stand'],sp,lay,frames['undergrowth'])
    issues['basis']='engineering_rule_or_schema_check'
    issues=pd.concat([issues,hierarchy_checks(frames['stand'],sp,lay,frames['undergrowth'])],ignore_index=True)
    agepath=Path(age_rules) if age_rules else Path(__file__).parent/'reference'/'age_group_rules.csv'
    ag,age_status=age_group_checks(sp,agepath)
    issues=pd.concat([issues,ag],ignore_index=True)
    if train:models,metrics=fit_models(sp,lay,out)
    else:
        models={t:joblib.load(out/'models'/f'{t}.joblib') for t in TASKS};metrics=[b['metrics'] for b in models.values()]
    rec=recommend(models,sp,lay)
    isolation=fit_isolation(sp,out,train)
    example={}
    if 'example_stand' in frames:
        esp,elay=prepare(frames['example_stand'],frames['example_species'])
        ei=audit(frames['example_stand'],esp,elay,frames['example_undergrowth'])
        ei['basis']='engineering_rule_or_schema_check'
        ei=pd.concat([ei,hierarchy_checks(frames['example_stand'],esp,elay,frames['example_undergrowth'])],ignore_index=True)
        er=recommend(models,esp,elay)
        issues=pd.concat([issues,ei],ignore_index=True);rec=pd.concat([rec,er],ignore_index=True)
        example=dict(stands=len(frames['example_stand']),species_rows=len(esp),layers=len(elay),issues=len(ei))
    issues.to_csv(out/'results'/'issues.csv',index=False,encoding='utf-8-sig')
    rec.to_csv(out/'results'/'recommendations.csv',index=False,encoding='utf-8-sig')
    ranking=pd.read_csv(out/'results'/'multivariate_ranking.csv',dtype={'stand':str,'layer':str,'species':str})
    label_metrics=evaluate_labels(labels,issues,rec,ranking)
    # Main predictions do not overwrite originals or become training labels.
    growthpath=Path(growth) if growth else out/'reference'/'growth_tables.csv'
    gr,gs=growth_check(lay,growthpath)
    if not gr.empty:gr.to_csv(out/'results'/'growth_comparisons.csv',index=False,encoding='utf-8-sig')
    profile=[]
    for name,d in frames.items():
        for c in d:
            profile.append(dict(table=name,column=c,rows=len(d),missing=int(d[c].isna().sum()),unique=int(d[c].nunique())))
    pd.DataFrame(profile).to_csv(out/'results'/'profile.csv',index=False,encoding='utf-8-sig')
    summary=dict(version='1.1 expert clarification 2026-10-25',main=dict(stands=len(frames['stand']),species_rows=len(sp),layers=len(lay),
         undergrowth_rows=len(frames['undergrowth'])),example=example,
         issue_counts=issues.groupby(['dataset','code']).size().rename('count').reset_index().to_dict('records'),
         recommendation_counts=rec.groupby(['dataset','target','status']).size().rename('count').reset_index().to_dict('records'),
         metrics=metrics,isolation=isolation,growth=gs,manifest=manifest,age_group_reference=age_status,
         detection_metrics=label_metrics,
         stock_units={'status':'unconfirmed_by_organizer','working_assumption':'area ha, layer stock m3/ha, total stock m3; scale hypotheses never applied automatically'},
         duplicate_policy='No species-row deletion. Full subtree equality requires separately identified complete export instances; ambiguous duplicate stand IDs stop joining.',
         limitations=['No confirmed real anomaly labels; no precision/recall claimed.',
                     'Training records passed screening but are not expert-verified.',
                     'No geographic forest-district mapping or verified growth tables supplied.',
                     'Broad screening cutoffs and stock tolerances are configurable assumptions.',
                     'Species stock convention is inconsistent; excluded from model features and totals.',
                     'No automatic source edits. Example workbook is not labelled ground truth.'])
    (out/'results'/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',default=str(Path(__file__).parent))
    p.add_argument('--predict-only',action='store_true');p.add_argument('--growth-tables')
    p.add_argument('--labels',help='CSV with explicitly verified annotation units; see reference/labels_template.csv')
    p.add_argument('--age-group-rules',help='Approved species and region age-group intervals')
    a=p.parse_args();run(a.data,a.out,not a.predict_only,a.growth_tables,a.labels,a.age_group_rules)
