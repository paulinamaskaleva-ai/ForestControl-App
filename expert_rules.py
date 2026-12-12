"""Expert clarification dated 2026-10-25. No automatic data edits."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

EVENT_COLUMNS=['dataset','stand','layer','species','source_row','level','field','code',
               'severity','observed','suggested','reason','basis']
NATURAL='Насаждение естественного происхождения'
TECHNICAL={'source_row','dataset','_rank','export_instance'}

def _value(x):
    if x is None or (not isinstance(x,(list,dict)) and pd.isna(x)):return None
    if isinstance(x,np.generic):x=x.item()
    return x

def _records(frame):
    cols=sorted(c for c in frame.columns if c not in TECHNICAL)
    rows=[{c:_value(r[c]) for c in cols} for _,r in frame.iterrows()]
    # Multiplicity matters: two identical child rows are not collapsed.
    return sorted(rows,key=lambda r:json.dumps(r,sort_keys=True,ensure_ascii=False))

def full_tree_fingerprint(parent,layers_and_species,undergrowth=None):
    """For two separately identified complete exports of the SAME stand/version.

    Caller must know ownership of child rows for each export instance. A flat
    join cannot establish that ownership. Stand identifiers and date stay in hash.
    """
    payload={'parent':{k:_value(v) for k,v in parent.items() if k not in TECHNICAL},
             'layer_species_rows':_records(layers_and_species),
             'undergrowth_rows':_records(undergrowth) if undergrowth is not None else None}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()

def hierarchy_checks(stands,sp,layers,under=None):
    events=[]
    layer_counts=layers[layers['layer'].notna()].groupby('stand').size()
    def emit(r,level,field,code,reason,severity='review',observed=None):
        e={c:r.get(c) for c in ['dataset','stand','layer','species','source_row']}
        e.update(level=level,field=field,code=code,severity=severity,observed=observed,
                 suggested=None,reason=reason,basis='organizer_clarification_2026-10-25')
        events.append(e)
    for _,r in stands.iterrows():
        for field in ['local_id','land_kind']:
            # A nonforest subtype may be in the separate nonforest column.
            absent=pd.isna(r.get(field))
            if field=='land_kind':absent=absent and pd.isna(r.get('nonforest_kind'))
            if absent:emit(r,'stand',field,'MISSING_REQUIRED_STAND_FIELD',
                'По уточнению организатора номер таксационного выдела и вид земель обязательны.', 'error')
        if r.get('land_kind')==NATURAL:
            if layer_counts.get(r['stand'],0)==0:emit(r,'stand','layer','MISSING_REQUIRED_LAYER',
                'У насаждения естественного происхождения отсутствует ярус.','error')
    # Empty layer numbers do not establish a valid layer.
    for _,r in sp[sp['layer'].isna()].iterrows():
        emit(r,'species','layer','MISSING_LAYER_NUMBER','У породной записи отсутствует номер яруса.','error')
    for _,r in sp.iterrows():
        if pd.isna(r.get('species')) or pd.isna(r.get('species_name')):
            emit(r,'species','species','MISSING_SPECIES_IDENTITY',
                 'Для породного элемента отсутствует код или наименование породы.','error')
    # Flat tables do not represent an empty layer with no species row. Detect
    # unknown identities, and record that missing-layer-species completeness is limited.
    for _,r in layers.iterrows():
        if pd.isna(r.get('layer_height')) and pd.isna(r.get('layer_height_shrub')):
            emit(r,'layer','height','MISSING_BOTH_LAYER_HEIGHTS',
                'Не заполнена ни древесная, ни кустарниковая средняя высота яруса.')
        h=r.get('layer_height')
        if pd.notna(h) and 0<h<=100 and not np.isclose(h,round(h),atol=1e-6):
            emit(r,'layer','layer_height','TREE_HEIGHT_PRECISION_REVIEW',
                'Организатор указал целые метры для древесной высоты. Возможно вычисленное среднее; проверить происхождение, не округлять автоматически.',observed=h)
        sh=r.get('layer_height_shrub')
        if pd.notna(sh) and not np.isclose(sh*10,round(sh*10),atol=1e-6):
            emit(r,'layer','layer_height_shrub','SHRUB_HEIGHT_PRECISION_REVIEW',
                'Организатор указал точность 0.1 м для кустарниковой высоты; проверить запись.',observed=sh)
    # Mandatory botanical details are not blindly demanded for trace admixtures.
    kind=stands.set_index('stand')['land_kind']
    dominant=sp[sp['dominant'].eq('Y') & sp['stand'].map(kind).eq(NATURAL)]
    for _,r in dominant.iterrows():
        for field in ['age','height','diameter','age_group']:
            if pd.isna(r.get(field)):
                emit(r,'species',field,'MISSING_CORE_STAND_CHARACTERISTIC',
                    'Нет ключевой характеристики преобладающей породы естественного насаждения. Правило применимости требует дальнейшего согласования.')
    return pd.DataFrame(events,columns=EVENT_COLUMNS)

def age_group_checks(sp,path):
    ref=pd.read_csv(path,dtype={'region':str,'species':str})
    required={'region','species','min_age','max_age','age_group','source'}
    if not required.issubset(ref):raise ValueError('Invalid age group reference schema')
    if ref.empty:return pd.DataFrame(columns=EVENT_COLUMNS),{'status':'not_available','reason':'No approved age-group intervals supplied'}
    if ref[list(required)].isna().any().any():raise ValueError('Incomplete age group reference')
    if (ref.min_age>ref.max_age).any():raise ValueError('Reversed age group interval')
    events=[]
    for _,r in sp[sp['age'].notna() & sp['age_group'].notna()].iterrows():
        sub=ref[ref.region.eq(str(r['region'])) & ref.species.eq(str(r['species'])) &
                ref.min_age.le(r['age']) & ref.max_age.ge(r['age'])]
        if sub.empty:continue
        if sub.age_group.nunique()!=1:raise ValueError('Ambiguous age group reference intervals')
        if str(r['age_group'])!=str(sub.iloc[0].age_group):
            e={c:r.get(c) for c in ['dataset','stand','layer','species','source_row']}
            e.update(level='species',field='age_group',code='AGE_GROUP_AGE_CONFLICT',severity='review',
                observed=r['age_group'],suggested=sub.iloc[0].age_group,
                reason=f'Возраст {r["age"]:g} вне группы по подключённому справочнику; проверить возраст и группу.',
                basis=sub.iloc[0].source);events.append(e)
    return pd.DataFrame(events,columns=EVENT_COLUMNS),{'status':'reference_enabled','events':len(events)}

def _key(v):
    return '' if pd.isna(v) else str(v).removesuffix('.0')

def evaluate_labels(path,issues,recommendations,ranking=None):
    """Metrics on explicit verified annotation units ONLY; absent labels != negatives."""
    if path is None:return {'status':'no_labels','precision':None,'recall':None,'f1':None}
    labels=pd.read_csv(path,dtype=str).fillna('')
    keys=['dataset','stand','level','layer','species','source_row','field']
    required=set(keys+['label','verified'])
    if not required.issubset(labels):raise ValueError('Invalid labels schema; see reference/labels_template.csv')
    labels=labels[labels.verified.isin(['1','true','True'])].copy()
    if labels.empty:return {'status':'no_verified_labels','precision':None,'recall':None,'f1':None}
    if not labels.label.isin(['0','1']).all():raise ValueError('Verified label must be 0 or 1')
    for c in keys:labels[c]=labels[c].map(_key)
    if labels.duplicated(keys).any():raise ValueError('Duplicate annotation units')
    if not labels.level.isin(['stand','layer','species','undergrowth']).all():raise ValueError('Unknown annotation level')
    for _,r in labels.iterrows():
        if not all(r[c] for c in ['dataset','stand','field']):raise ValueError('Missing annotation identity')
        if r.level in ['species','undergrowth'] and not r.source_row:raise ValueError('Species annotations need source_row to distinguish repeated cohorts')
        if r.level in ['layer','species'] and not r.layer:raise ValueError('Layer annotation needs layer')
    predictions=issues.copy()
    sr=recommendations[recommendations.status.eq('statistical_suspicion')].copy()
    sr['field']=sr.target;sr['level']=np.where(sr.target.eq('stock'),'layer','species')
    predictions=pd.concat([predictions,sr],ignore_index=True)
    if ranking is not None:
        rr=ranking[ranking.review.astype(str).str.lower().eq('true')].copy();rr['field']='__record__';rr['level']='species'
        predictions=pd.concat([predictions,rr],ignore_index=True)
    for c in keys:
        if c not in predictions:predictions[c]=''
        predictions[c]=predictions[c].map(_key)
    predicted=[]
    for _,r in labels.iterrows():
        match=pd.Series(True,index=predictions.index)
        for c in keys:
            if r[c]:match &= predictions[c].eq(r[c])
        predicted.append(int(match.any()))
    y=labels.label.astype(int).to_numpy();pred=np.array(predicted)
    tp=int(((y==1)&(pred==1)).sum());fp=int(((y==0)&(pred==1)).sum())
    fn=int(((y==1)&(pred==0)).sum());tn=int(((y==0)&(pred==0)).sum())
    return dict(status='verified_labeled_subset_only',annotation_units=len(y),tp=tp,fp=fp,fn=fn,tn=tn,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                note='Missing annotation rows are excluded, not counted as correct. Metrics apply only to explicitly verified units and frozen source version.')
