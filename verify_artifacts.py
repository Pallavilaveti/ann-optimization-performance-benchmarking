"""Verify every checkpoint reloads and reproduces its recorded test metrics."""
import json, numpy as np, pandas as pd, torch
from src.data import load
from src.model import build
from run_benchmark import evaluate, metrics
torch.set_num_threads(2)
configs=json.load(open('experiments/final_configs.json'))
_,_,x,y,*_=load('data/raw'); x=torch.tensor(x,dtype=torch.float32)/255; y=torch.tensor(y,dtype=torch.long)
rows=pd.read_csv('experiments/final_runs.csv')
for r in rows.itertuples():
    m=build(configs['baseline' if r.variant=='baseline' else 'optimized']).eval()
    if r.variant=='int8': m=torch.ao.quantization.quantize_dynamic(m,{torch.nn.Linear},dtype=torch.qint8)
    m.load_state_dict(torch.load(f'models/{r.variant}_seed{r.seed}.pt',map_location='cpu',weights_only=True))
    _,pred=evaluate(m,x,y); calc=metrics(y.numpy(),pred)
    assert abs(calc['macro_f1']-r.macro_f1)<1e-9,(r.variant,r.seed,calc)
    assert abs(calc['accuracy']-r.accuracy)<1e-9
print(f'PASS: {len(rows)} checkpoints reloaded and reproduced test accuracy and macro-F1.')
