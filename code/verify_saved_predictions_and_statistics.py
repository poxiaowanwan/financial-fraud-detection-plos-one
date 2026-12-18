#!/usr/bin/env python3
"""Run from the repository root. Verification from saved predictions, NOT model refitting."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve

root=Path(__file__).resolve().parent.parent
p=root/'data'
o=pd.read_csv(p/'OOT_2023_2024_Anonymized_Model_Predictions.csv',dtype={'Firm_ID':str})
v=pd.read_csv(p/'Validation_2022_Anonymized_Calibrated_Probabilities.csv',dtype={'Firm_ID':str})
s3=pd.read_csv(p/'S3_Paired_Firm_Bootstrap_Replications.csv')
s3_sum=pd.read_csv(p/'S3_Paired_Firm_Bootstrap_Summary.csv')
s9=pd.read_csv(p/'S9_MDA_Ablation_Bootstrap_Replications.csv')
threshold=pd.read_csv(p/'Validation_2022_Selected_Thresholds.csv')
reported=pd.read_csv(p/'OOT_Five_Model_Reported_Metrics_And_Confusion.csv')
assert len(o)==11237 and int(o.Retrospective_Label.sum())==916 and o.Firm_ID.nunique()==5658
assert len(v)==5538 and int(v.Retrospective_Label.sum())==528
assert set(v.validation_role)=={'calibration','threshold_selection'}
a=v.loc[v.validation_role=='calibration','Firm_ID']; b=v.loc[v.validation_role=='threshold_selection','Firm_ID']
assert not(set(a)&set(b))
assert len(a)==len(b)==2769
models=['NewOptuna','Lasso','RandomForest','XGBoost','LightGBM_Default']
y=o.Retrospective_Label.to_numpy(dtype=int)
print('OOT saved prediction metrics and confusion matrices')
for m in models:
    prob=o[f'Prob_Calibrated_{m}'].to_numpy(float)
    pred=o[f'Predicted_Class_{m}'].to_numpy(int)
    met={'AUC':roc_auc_score(y,prob),'AP':average_precision_score(y,prob),'Brier':brier_score_loss(y,prob)}
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    ref=reported.set_index('Model').loc[m]
    for k,actual in met.items(): assert np.isclose(actual,ref[k],atol=1e-6,rtol=0),(m,k,actual,ref[k])
    assert (tp,fp,tn,fn)==tuple(int(ref[k]) for k in ['TP','FP','TN','FN']),m
    # Floating-point export may place ties a few ULP below the stored F1 threshold.
    t=float(threshold.set_index('Model').loc[m,'Threshold'])
    calc=(prob>=t)|np.isclose(prob,t,rtol=0,atol=1e-12)
    assert np.array_equal(calc.astype(int),pred),m
    sub=v[v.validation_role=='threshold_selection']
    z=sub.Retrospective_Label.to_numpy(dtype=int)
    q=sub[f'Prob_Calibrated_{m}'].to_numpy(float)
    pr,re,tt=precision_recall_curve(z,q)
    f1=2*pr[:-1]*re[:-1]/(pr[:-1]+re[:-1]+1e-12)
    ft=float(tt[int(np.nanargmax(f1))])
    assert np.isclose(ft,t,atol=1e-9,rtol=0),(m,ft,t)
    print(m,{k:round(val,6) for k,val in met.items()},'TP FP TN FN',tp,fp,tn,fn,'threshold',round(ft,6))
assert len(s3)==12000 and s3.Bootstrap.nunique()==1000
assert len(s3_sum)==12
for _,r in s3_sum.iterrows():
    x=s3.loc[(s3.Model_A==r.Model_A)&(s3.Model_B==r.Model_B)&(s3.Metric==r.Metric),'Difference'].to_numpy()
    assert len(x)==1000
    lo,hi=np.quantile(x,[.025,.975])
    assert np.isclose(lo,r.CI_95_Lower,rtol=0,atol=1e-10)
    assert np.isclose(hi,r.CI_95_Upper,rtol=0,atol=1e-10)
assert len(s9)==1000
ab={'Delta_AUC':-0.002397,'Delta_AP':0.004842,'Delta_Brier':-0.000825}
for k,expected in ab.items():
    full=o.Prob_Calibrated_NewOptuna.to_numpy(float)
    base=o.Prob_Calibrated_MDABase.to_numpy(float)
    if k=='Delta_AUC': diff=roc_auc_score(y,full)-roc_auc_score(y,base)
    elif k=='Delta_AP': diff=average_precision_score(y,full)-average_precision_score(y,base)
    else: diff=brier_score_loss(y,full)-brier_score_loss(y,base)
    assert np.isclose(diff,expected,rtol=0,atol=1e-6)
    x=s9[k].to_numpy(float)
    print(k,'point',round(diff,6),'95% percentile',np.quantile(x,[.025,.975]),'98.33% percentile',np.quantile(x,[.05/6,1-.05/6]))
print('PASS: all main fixed-prediction, validation-threshold, archived S3/S9 checks')
