"""Run from repository root. Test data is never passed to the search objective."""
import argparse, copy, json, platform, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch, optuna
from torch import nn
from torch.nn.utils import prune
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from src.data import load, CLASSES, FILES
from src.model import build, optimizer

BASE=dict(hidden=[256,128],activation='relu',init='he',bn=False,dropout=0.,lr=.01,batch=64,optimizer='sgd',scheduler='none',l1=0.,l2=0.,early=False)
SEEDS=[42,123,2026]
def metrics(y,p):
    return dict(accuracy=accuracy_score(y,p), macro_f1=f1_score(y,p,average='macro',zero_division=0),precision=precision_score(y,p,average='macro',zero_division=0),recall=recall_score(y,p,average='macro',zero_division=0))
@torch.inference_mode()
def evaluate(m,x,y):
    m.eval()
    z=torch.cat([m(t) for t in x.split(512)])
    return float(nn.functional.cross_entropy(z,y)), z.argmax(1).numpy()
def fit(c,seed,epochs,x,y,v,w):
    torch.manual_seed(seed)
    m=build(c); opt=optimizer(m,c)
    schedule=None
    if c['scheduler']=='step': schedule=torch.optim.lr_scheduler.StepLR(opt,max(1,epochs//2),gamma=.3)
    if c['scheduler']=='cosine': schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    g=torch.Generator().manual_seed(seed); hist=[]; best=float('inf'); best_state=None; stale=0
    t=time.perf_counter()
    for e in range(epochs):
        m.train(); total=0.; seen=0; correct=0
        for ids in torch.randperm(len(y),generator=g).split(c['batch']):
            if len(ids)==1 and c['bn']: continue
            opt.zero_grad(); z=m(x[ids]); loss=nn.functional.cross_entropy(z,y[ids])
            obj=loss
            if c['l1']: obj=obj+c['l1']*sum(p.abs().sum() for p in m.parameters() if p.ndim>1)
            obj.backward(); opt.step()
            total+=loss.item()*len(ids); seen+=len(ids); correct+=int((z.argmax(1)==y[ids]).sum())
        vl,p=evaluate(m,v,w); score=metrics(w.numpy(),p)
        hist.append(dict(epoch=e+1,train_loss=total/seen,train_accuracy=correct/seen,val_loss=vl,val_accuracy=score['accuracy'],val_macro_f1=score['macro_f1'],lr=opt.param_groups[0]['lr']))
        if vl<best-1e-5: best=vl; best_state=copy.deepcopy(m.state_dict()); stale=0; best_epoch=e+1
        else: stale+=1
        if schedule: schedule.step()
        if c['early'] and stale>=2: break
    elapsed=time.perf_counter()-t
    m.load_state_dict(best_state); vl,p=evaluate(m,v,w)
    return m,dict(**metrics(w.numpy(),p),val_loss=vl,seconds=elapsed,epochs_run=len(hist),best_epoch=best_epoch,parameters=sum(p.numel() for p in m.parameters())),hist
def main():
    p=argparse.ArgumentParser(); p.add_argument('--profile',choices=['screen','full'],default='screen'); p.add_argument('--threads',type=int,default=2); a=p.parse_args()
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    R=Path('experiments'); R.mkdir(exist_ok=True); Path('models').mkdir(exist_ok=True)
    x,y,xt,yt,train,val,screen=load('data/raw')
    np.savez(R/'split_indices.npz',train=train,validation=val,screen=screen)
    def tensors(x,y): return torch.tensor(x,dtype=torch.float32)/255.,torch.tensor(y,dtype=torch.long)
    x,y=tensors(x,y); xx,yy=tensors(xt,yt)
    si=screen if a.profile=='screen' else train
    epochs=3 if a.profile=='screen' else 50
    final_epochs=5 if a.profile=='screen' else 50
    seeds=SEEDS[:2] if a.profile=='screen' else SEEDS
    manifest=dict(profile=a.profile,screen_train=len(si),validation=len(val),final_train=len(train),test=len(yt),screen_epochs=epochs,final_epochs=final_epochs,screen_seeds=seeds,final_seeds=SEEDS,threads=a.threads,torch=torch.__version__,optuna=optuna.__version__,python=platform.python_version(),platform=platform.platform(),tuning_trials=4,split_seed=2026,selection='highest mean validation macro F1, ties alphabetical; checkpoints chosen by minimum validation loss',test_policy='evaluation only after all choices frozen',data_md5=FILES)
    (R/'manifest.json').write_text(json.dumps(manifest,indent=2))
    cache={}; rows=[]; history=[]; choices=[]
    sx,sy=x[si],y[si]; vx,vy=x[val],y[val]
    def screen_eval(group,label,c):
        scores=[]
        for seed in seeds:
            key=(json.dumps(c,sort_keys=True),seed)
            if key not in cache:
                _,r,h=fit(c,seed,epochs,sx,sy,vx,vy); cache[key]=(r,h)
            r,h=cache[key]
            rows.append(dict(experiment=group,variant=label,seed=seed,config=json.dumps(c),**r))
            history.extend(dict(experiment=group,variant=label,seed=seed,**item) for item in h)
            scores.append(r['macro_f1'])
        pd.DataFrame(rows).to_csv(R/'validation_runs.csv',index=False)
        print(group,label,round(np.mean(scores),4),flush=True)
        return float(np.mean(scores))
    def stage(group,c,variants):
        candidates=[]
        for label,change in variants.items():
            conf={**c,**change}; candidates.append((screen_eval(group,label,conf),label,conf))
        score,label,conf=sorted(candidates,key=lambda z:(-z[0],z[1]))[0]
        choices.append(dict(experiment=group,winner=label,validation_macro_f1=score,config=conf))
        return conf
    screen_eval('01_baseline','baseline',BASE)
    c=stage('02_optimizer',BASE,{k:{'optimizer':k,'lr':.01} for k in ['sgd','momentum','rmsprop','adam']})
    c=stage('03_activation',c,{k:{'activation':k} for k in ['relu','sigmoid','tanh','leaky_relu']})
    c=stage('04_initialization',c,{k:{'init':k} for k in ['he','xavier','normal']})
    c=stage('05_architecture',c,{'128':{'hidden':[128]},'256-128':{'hidden':[256,128]},'256-128-64':{'hidden':[256,128,64]}})
    c=stage('06_batch_size',c,{str(k):{'batch':k} for k in [32,64,128,256]})
    c=stage('07_learning_rate',c,{str(k):{'lr':k} for k in [.0001,.001,.01,.1]})
    c=stage('08_scheduler',c,{k:{'scheduler':k} for k in ['none','step','cosine']})
    c=stage('09_regularization',c,{'none':{'l1':0.,'l2':0.,'dropout':0.},'l1':{'l1':1e-6,'l2':0.,'dropout':0.},'l2':{'l1':0.,'l2':1e-4,'dropout':0.},'dropout':{'l1':0.,'l2':0.,'dropout':.2}})
    c=stage('10_batch_norm',c,{'off':{'bn':False},'on':{'bn':True}})
    c=stage('11_early_stopping',c,{'off':{'early':False},'on':{'early':True}})
    # Equal four-trial budgets, same categorical search space and matched seeds.
    space={'lr':[.001,.01],'dropout':[0.,.2]}
    samplers={'grid':optuna.samplers.GridSampler(space,seed=42),'random':optuna.samplers.RandomSampler(seed=42),'bayesian_tpe':optuna.samplers.TPESampler(seed=42,n_startup_trials=1)}
    trials=[]; candidates=[(screen_eval('12_search','pre_search',c),'pre_search',c)]
    for name,sampler in samplers.items():
        study=optuna.create_study(direction='maximize',sampler=sampler)
        def objective(trial):
            params={k:trial.suggest_categorical(k,v) for k,v in space.items()}
            conf={**c,**params}
            score=screen_eval('12_search',f'{name}_{trial.number}',conf)
            trials.append(dict(method=name,trial=trial.number,score=score,**params))
            return score
        study.optimize(objective,n_trials=4)
        candidates.append((study.best_value,name,{**c,**study.best_params}))
    pd.DataFrame(trials).to_csv(R/'search_trials.csv',index=False)
    score,label,c=sorted(candidates,key=lambda z:(-z[0],z[1]))[0]
    choices.append(dict(experiment='12_search',winner=label,validation_macro_f1=score,config=c))
    (R/'choices.json').write_text(json.dumps(choices,indent=2))
    (R/'final_configs.json').write_text(json.dumps({'baseline':BASE,'optimized':c},indent=2))
    pd.DataFrame(history).to_csv(R/'validation_history.csv',index=False)
    final=[]; final_hist=[]; cm={}
    # Freeze all variants before evaluating test. Report all variants, no test-based selection.
    def benchmark(m,name,seed,config,train_info,sparsity=0.):
        m.eval(); vl,pv=evaluate(m,vx,vy); loss,pred=evaluate(m,xx,yy)
        path=Path('models')/f'{name}_seed{seed}.pt'
        torch.save(m.state_dict(),path)
        batch=xx[:128]
        with torch.inference_mode():
            for _ in range(10): m(batch)
            timings=[]
            for _ in range(50):
                t=time.perf_counter_ns(); m(batch); timings.append((time.perf_counter_ns()-t)/1e6)
        cm[f'{name}_{seed}']=confusion_matrix(yy.numpy(),pred,labels=np.arange(10)).tolist()
        final.append(dict(variant=name,seed=seed,**metrics(yy.numpy(),pred),test_loss=loss,validation_macro_f1=metrics(vy.numpy(),pv)['macro_f1'],size_bytes=path.stat().st_size,median_batch128_ms=float(np.median(timings)),p95_batch128_ms=float(np.percentile(timings,95)),sparsity=sparsity,parent_train_seconds=train_info['seconds'],parent_epochs=train_info['epochs_run'],parameters=train_info['parameters']))
        pd.DataFrame(final).to_csv(R/'final_runs.csv',index=False)
        print('FINAL',name,seed,final[-1]['macro_f1'],flush=True)
    for seed in SEEDS:
        for name,conf in [('baseline',BASE),('optimized',c)]:
            m,info,h=fit(conf,seed,final_epochs,x[train],y[train],vx,vy)
            final_hist.extend(dict(variant=name,seed=seed,**item) for item in h)
            benchmark(m,name,seed,conf,info)
            if name=='optimized':
                for amount in [.2,.4,.6]:
                    pm=copy.deepcopy(m); linear=[(layer,'weight') for layer in pm.modules() if isinstance(layer,nn.Linear)]
                    prune.global_unstructured(linear,pruning_method=prune.L1Unstructured,amount=amount)
                    for layer,attr in linear: prune.remove(layer,attr)
                    zeros=sum(int((layer.weight==0).sum()) for layer,_ in linear); total=sum(layer.weight.numel() for layer,_ in linear)
                    benchmark(pm,f'pruned_{int(amount*100)}',seed,conf,info,zeros/total)
                qm=torch.ao.quantization.quantize_dynamic(copy.deepcopy(m).eval(),{nn.Linear},dtype=torch.qint8)
                benchmark(qm,'int8',seed,conf,info)
    pd.DataFrame(final_hist).to_csv(R/'final_history.csv',index=False)
    (R/'confusion_matrices.json').write_text(json.dumps(cm))
    print('COMPLETE',flush=True)
if __name__=='__main__': main()
