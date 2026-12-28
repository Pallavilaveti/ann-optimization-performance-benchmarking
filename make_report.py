"""Generate figures, evidence-based report and resume guidance only from saved runs."""
from pathlib import Path
import json, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data import load,CLASSES
R=Path('experiments'); P=Path('reports'); F=P/'figures'; F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'figure.dpi':130,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
m=json.loads((R/'manifest.json').read_text())
v=pd.read_csv(R/'validation_runs.csv'); h=pd.read_csv(R/'validation_history.csv')
f=pd.read_csv(R/'final_runs.csv'); fh=pd.read_csv(R/'final_history.csv')
tr=pd.read_csv(R/'search_trials.csv'); choices=json.loads((R/'choices.json').read_text())
summary=v.groupby(['experiment','variant']).agg(macro_f1_mean=('macro_f1','mean'),macro_f1_sd=('macro_f1','std'),accuracy_mean=('accuracy','mean'),seconds_mean=('seconds','mean'),epochs_mean=('epochs_run','mean')).reset_index()
summary.to_csv(R/'validation_summary.csv',index=False)
fs=f.groupby('variant',sort=False).agg(accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),macro_f1_mean=('macro_f1','mean'),macro_f1_sd=('macro_f1','std'),size_bytes=('size_bytes','mean'),latency_ms=('median_batch128_ms','mean'),sparsity=('sparsity','mean'),train_seconds=('parent_train_seconds','mean')).reset_index()
fs.to_csv(R/'final_summary.csv',index=False)
def save(fig,name):
    fig.tight_layout(); fig.savefig(F/name,bbox_inches='tight'); plt.close(fig)
x,y,xt,yt,a,b,s=load('data/raw')
fig,axs=plt.subplots(2,5,figsize=(10,4))
for i,ax in enumerate(axs.flat):
    ax.imshow(x[np.flatnonzero(y==i)[0]].reshape(28,28),cmap='gray'); ax.set_title(CLASSES[i]); ax.axis('off')
save(fig,'01_dataset.png')
fig,ax=plt.subplots(figsize=(9,4)); xx=np.arange(10)
ax.bar(xx-.25,np.bincount(y[a]),.25,label='Train'); ax.bar(xx,np.bincount(y[b]),.25,label='Validation'); ax.bar(xx+.25,np.bincount(yt),.25,label='Test'); ax.set_xticks(xx,CLASSES,rotation=35,ha='right'); ax.set_ylabel('Images'); ax.legend(); save(fig,'02_class_balance.png')
fig,ax=plt.subplots(figsize=(7,4)); d=summary[summary.experiment=='02_optimizer']
ax.bar(d.variant,d.macro_f1_mean,yerr=d.macro_f1_sd,color='#367d9d',capsize=4); ax.set_ylim(0,1); ax.set_ylabel('Validation macro-F1'); ax.set_title('Fixed-LR optimizer comparison (mean ± sample SD)'); save(fig,'03_optimizers.png')
fig,ax=plt.subplots(figsize=(8,4)); d=h[h.experiment=='02_optimizer']
for name,z in d.groupby('variant'):
    q=z.groupby('epoch').val_loss.mean(); ax.plot(q.index,q.values,marker='o',label=name)
ax.set(xlabel='Epoch',ylabel='Mean validation cross-entropy',title='Optimizer learning curves'); ax.legend(); save(fig,'04_optimizer_curves.png')
groups=[g for g in summary.experiment.unique() if g not in ['01_baseline','02_optimizer','12_search']]
fig,axs=plt.subplots(3,3,figsize=(13,9))
for ax,g in zip(axs.flat,groups):
    d=summary[summary.experiment==g].sort_values('macro_f1_mean'); ax.barh(d.variant,d.macro_f1_mean,xerr=d.macro_f1_sd,color='#387c86'); ax.set_xlim(0,1); ax.set_title(g.replace('_',' ')); ax.set_xlabel('Validation macro-F1')
save(fig,'05_ablation_sweeps.png')
fig,ax=plt.subplots(figsize=(7,4))
for name,d in tr.groupby('method'):
    d=d.sort_values('trial'); ax.plot(d.trial+1,d.score.cummax(),marker='o',label=name)
ax.set(xlabel='Trial',ylabel='Best mean validation macro-F1',title='Equal trial-budget search'); ax.legend(); save(fig,'06_search.png')
fig,axs=plt.subplots(1,2,figsize=(10,4))
for name,d in fh.groupby('variant'):
    q=d.groupby('epoch')[['train_loss','val_loss']].mean()
    for ax,col in zip(axs,['train_loss','val_loss']): ax.plot(q.index,q[col],marker='o',label=name);ax.set(xlabel='Epoch',ylabel=col.replace('_',' ')); ax.legend()
save(fig,'07_final_curves.png')
fig,axs=plt.subplots(1,3,figsize=(14,4))
for ax,col,label in zip(axs,['macro_f1_mean','size_bytes','latency_ms'],['Test macro-F1','State dict size (KiB)','Batch-128 median latency (ms)']):
    data=fs[col]/1024 if col=='size_bytes' else fs[col]; ax.bar(fs.variant,data,color=['#9aa1a4','#277f94','#8aac9c','#8aac9c','#8aac9c','#db935d']); ax.tick_params(axis='x',rotation=45); ax.set_ylabel(label)
    if col=='macro_f1_mean': ax.set_ylim(0,1)
save(fig,'08_final_comparison.png')
cm=json.loads((R/'confusion_matrices.json').read_text())
class_rows=[]
for key,matrix in cm.items():
    variant, seed=key.rsplit('_',1); arr=np.asarray(matrix,dtype=float)
    for i,label in enumerate(CLASSES):
        tp=arr[i,i]; support=arr[i,:].sum(); predicted=arr[:,i].sum()
        precision=tp/predicted if predicted else 0.; recall=tp/support if support else 0.
        class_rows.append(dict(variant=variant,seed=int(seed),class_name=label,support=int(support),precision=precision,recall=recall,f1=2*precision*recall/(precision+recall) if precision+recall else 0.))
pd.DataFrame(class_rows).to_csv(R/'per_class_metrics.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(12,5))
for ax,name in zip(axs,['baseline','optimized']):
    arr=np.mean([np.array(cm[f'{name}_{seed}']) for seed in m['final_seeds']],axis=0)
    im=ax.imshow(arr,cmap='Blues'); ax.set_xticks(range(10),CLASSES,rotation=65,ha='right'); ax.set_yticks(range(10),CLASSES); ax.set(xlabel='Predicted',ylabel='True',title=name+' (average counts)')
    for i in range(10):
        for j in range(10): ax.text(j,i,f'{arr[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if arr[i,j]>550 else 'black')
save(fig,'09_confusion_matrices.png')
b=fs.set_index('variant').loc['baseline']; o=fs.set_index('variant').loc['optimized']; q=fs.set_index('variant').loc['int8']
delta=(o.macro_f1_mean-b.macro_f1_mean)*100; reduction=(1-q.size_bytes/o.size_bytes)*100
def pct(x): return f'{100*x:.2f}%'
def table(df,cols):
    lines=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for row in df[cols].itertuples(index=False,name=None):
        lines.append('| '+' | '.join(f'{i:.4f}' if isinstance(i,float) else str(i) for i in row)+' |')
    return '\n'.join(lines)
report=f"""# Measured results — {m['profile']} profile

Executed screening: {m['screen_train']:,} images, {m['screen_epochs']} maximum epochs, seeds {m['screen_seeds']}. Final benchmark: {m['final_train']:,} training, {m['validation']:,} validation and {m['test']:,} official test examples, {m['final_epochs']} maximum epochs and seeds {m['final_seeds']}.

## Validation selection

{table(pd.DataFrame(choices),['experiment','winner','validation_macro_f1'])}

## Final held-out benchmark

Sample standard deviations are over three seeds, not confidence intervals. Size denotes serialized state-dict bytes; latency denotes the mean of each seed's median latency in milliseconds for 128 images.

{table(fs,['variant','accuracy_mean','accuracy_sd','macro_f1_mean','macro_f1_sd','size_bytes','latency_ms','sparsity'])}

Baseline mean test accuracy {pct(b.accuracy_mean)}, optimized {pct(o.accuracy_mean)}. Macro-F1 change {delta:+.2f} percentage points. INT8 size reduction versus optimized FP32 {reduction:.2f}%; INT8 macro-F1 {pct(q.macro_f1_mean)}. Latency is hardware-specific.

Early stopping: {v[v.experiment=='11_early_stopping'][['variant','seed','epochs_run','best_epoch']].to_dict('records')}. If both variants ran the same number of epochs, no early-stop savings were demonstrated.

## Interpretation and limitations

All 15 categories were exercised in this run, not the 50-epoch full protocol. Compare alternatives only within their stage; the greedy search does not isolate interactions. The screen subset may not rank models the same as the full training data. Four Optuna trials per sampler are insufficient to claim superiority. Test metrics are descriptive of a predeclared set of variants; none were chosen on test performance. Unstructured pruning uses dense state dicts and no fine-tuning. Size savings and timing changes are reported even when unfavorable. Hardware and seed differences may alter exact results.

See figures, raw experiment CSVs, frozen configs and manifest.
"""
(P/'FINAL_REPORT.md').write_text(report)
(P/'RESUME_POINTS.md').write_text(f"""# Resume draft — verified evidence only

**ANN Optimization | Deep Learning & Neural Network Benchmarking**

- Implemented a PyTorch MLP on genuine Fashion-MNIST (70,000 images), with stratified 54,000/6,000 development-train/validation split and an untouched 10,000-image official test set for final evaluation.
- Ran controlled optimizer, activation, initialization, architecture, regularization and LR experiments; compared Grid, Random and TPE search with four trials each; final three-seed test macro-F1 changed from {pct(b.macro_f1_mean)} to {pct(o.macro_f1_mean)} ({delta:+.2f} percentage points).
- Benchmarked 20%, 40% and 60% unstructured pruning and dynamic INT8 quantization; INT8 reduced serialized model size by {reduction:.2f}% vs. optimized FP32, with {pct(q.macro_f1_mean)} mean test macro-F1.

Only use these bullets after you can explain and reproduce the pipeline. The executed screening budget was {m['screen_train']:,} images, {m['screen_epochs']} epochs, {len(m['screen_seeds'])} seeds; final full-training runs used {m['final_epochs']} epochs and three seeds. No claim of state-of-the-art or long-run convergence.
""")
print(fs.to_string(index=False))
