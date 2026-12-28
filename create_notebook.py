from pathlib import Path
import nbformat as n
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
nb=n.v4.new_notebook()
def md(s): return n.v4.new_markdown_cell(s)
def code(s): return n.v4.new_code_cell(s)
nb.cells=[
md('# ANN Optimization and Performance Benchmarking\nExecuted analysis of measured PyTorch and Optuna experiments. This notebook reads the shipped experiment logs; training is reproducible via run_benchmark.py. See README for the screen/full protocols.'),
code("""from pathlib import Path
import json, numpy as np, pandas as pd
from IPython.display import display, Image
if not Path('experiments').exists():
    import os
    os.chdir('..')
from src.data import load, CLASSES
R=Path('experiments')
manifest=json.loads((R/'manifest.json').read_text())
print(json.dumps(manifest,indent=2))"""),
md('## 1. Genuine data and split verification\nThe original official test set is held separate. The screening subset is drawn only from development-training.'),
code("""x,y,xt,yt,train,val,screen=load('data/raw')
print('Original train:',x.shape,'Official test:',xt.shape)
print('Train:',len(train),'validation:',len(val),'screen:',len(screen))
assert not set(train)&set(val)
assert set(screen)<=set(train)
display(pd.DataFrame({'class':CLASSES,'train':np.bincount(y[train]),'validation':np.bincount(y[val]),'test':np.bincount(yt)}))
display(Image(filename='reports/figures/01_dataset.png'))"""),
md('## 2. Baseline and optimizer comparison\nFixed shared learning rate; multiple matched seeds. Validation macro-F1 selects the candidate.'),
code("""v=pd.read_csv(R/'validation_summary.csv')
display(v[v.experiment.isin(['01_baseline','02_optimizer'])])
display(Image(filename='reports/figures/03_optimizers.png'))
display(Image(filename='reports/figures/04_optimizer_curves.png'))"""),
md('## 3. Controlled stagewise experiments\nActivation, initialization, architecture, batch size, learning rate, scheduling, regularization, batch normalization and early stopping. Only one factor changes within each stage.'),
code("""display(v[~v.experiment.isin(['01_baseline','02_optimizer','12_search'])])
display(Image(filename='reports/figures/05_ablation_sweeps.png'))"""),
md('## 4. Optuna search\nFour objective requests per sampler, same discrete space and seeds. Repeated configurations are cached; these results do not establish search-method superiority.'),
code("""display(pd.read_csv(R/'search_trials.csv'))
display(Image(filename='reports/figures/06_search.png'))
print(json.dumps(json.loads((R/'final_configs.json').read_text()),indent=2))"""),
md('## 5. Frozen final models, pruning and dynamic INT8\nFinal metrics are measured on the official test split; test results are not used to choose configurations. Pruning is dense unstructured zeroing and dynamic INT8 applies only to Linear layers.'),
code("""display(pd.read_csv(R/'final_runs.csv'))
display(pd.read_csv(R/'final_summary.csv'))
for name in ['07_final_curves.png','08_final_comparison.png','09_confusion_matrices.png']:
    display(Image(filename='reports/figures/'+name))"""),
md('## 6. Reproducibility and limitations\nThe saved run is a short-budget benchmark, not a 50-epoch study. Validation reuse, stagewise choices, fixed split and small search space limit generalizability. See FINAL_REPORT.md and SOURCES.md for detailed interpretation and dataset attribution.'),
code("""print(Path('reports/RESUME_POINTS.md').read_text())""")]
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}}
path=Path('notebooks/ANN_Optimization.ipynb')
# Execute each code cell inside a shared IPython shell. Unlike nbclient's
# separate ZMQ kernel, the in-process approach works in restricted sandboxes.
shell=InteractiveShell.instance()
count=0
for cell in nb.cells:
    if cell.cell_type!='code': continue
    count+=1
    with capture_output(stdout=True,stderr=True,display=True) as captured:
        result=shell.run_cell(cell.source,store_history=False)
    if result.error_before_exec or result.error_in_exec:
        raise RuntimeError(captured.stderr or captured.stdout) from (result.error_before_exec or result.error_in_exec)
    cell.execution_count=count
    cell.outputs=[]
    if captured.stdout: cell.outputs.append(n.v4.new_output('stream',name='stdout',text=captured.stdout))
    if captured.stderr: cell.outputs.append(n.v4.new_output('stream',name='stderr',text=captured.stderr))
    for item in captured.outputs:
        cell.outputs.append(n.v4.new_output('display_data',data=item.data,metadata=item.metadata))
nb.metadata['execution_method']='IPython in-process shared shell (ZMQ kernel unavailable in restricted execution environment)'
n.validate(nb)
n.write(nb,path)
print('Notebook executed:',path)
