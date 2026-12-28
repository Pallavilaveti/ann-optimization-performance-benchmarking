"""Load one saved checkpoint and predict a genuine held-out Fashion-MNIST example."""
import argparse,json,torch
from src.data import load,CLASSES
from src.model import build
p=argparse.ArgumentParser()
p.add_argument('--variant',choices=['baseline','optimized','pruned_20','pruned_40','pruned_60','int8'],default='optimized')
p.add_argument('--seed',type=int,default=42)
p.add_argument('--index',type=int,default=0)
a=p.parse_args()
torch.set_num_threads(2)
c=json.load(open('experiments/final_configs.json'))['baseline' if a.variant=='baseline' else 'optimized']
m=build(c).eval()
if a.variant=='int8':
    m=torch.ao.quantization.quantize_dynamic(m,{torch.nn.Linear},dtype=torch.qint8)
m.load_state_dict(torch.load(f'models/{a.variant}_seed{a.seed}.pt',map_location='cpu',weights_only=True))
_,_,x,y,*_=load('data/raw')
with torch.inference_mode(): pred=m(torch.tensor(x[a.index:a.index+1],dtype=torch.float32)/255.).argmax(1).item()
print('Prediction:',CLASSES[pred],'| True:',CLASSES[y[a.index]])
