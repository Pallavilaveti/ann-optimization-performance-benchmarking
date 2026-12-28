"""Download and verify the official gzip IDX files, no synthetic fallback."""
from pathlib import Path
import gzip, hashlib, struct, urllib.request
import numpy as np
from sklearn.model_selection import train_test_split

FILES = {'train-images-idx3-ubyte.gz':'8d4fb7e6c68d591d4c3dfef9ec88bf0d',
'train-labels-idx1-ubyte.gz':'25c81989df183df01b3e8a0aad5dffbe',
't10k-images-idx3-ubyte.gz':'bef4ecab320f06d8554ea6380940ec79',
't10k-labels-idx1-ubyte.gz':'bb300cfdad3c16e7a12a480ee83cd310'}
BASE = 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'
CLASSES = ['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
def load(root):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    for name, md5 in FILES.items():
        p=root/name
        if not p.exists(): urllib.request.urlretrieve(BASE+name,p)
        if hashlib.md5(p.read_bytes()).hexdigest()!=md5: raise ValueError(f'Checksum mismatch: {name}')
    def read(name, images):
        with gzip.open(root/name,'rb') as f:
            b=f.read()
        magic,n=struct.unpack('>II', b[:8])
        assert magic==(2051 if images else 2049)
        if images:
            assert struct.unpack('>II',b[8:16])==(28,28)
            return np.frombuffer(b[16:],dtype=np.uint8).reshape(n,784).copy()
        return np.frombuffer(b[8:],dtype=np.uint8).copy()
    x,y=read('train-images-idx3-ubyte.gz',True),read('train-labels-idx1-ubyte.gz',False)
    xt,yt=read('t10k-images-idx3-ubyte.gz',True),read('t10k-labels-idx1-ubyte.gz',False)
    assert x.shape==(60000,784) and xt.shape==(10000,784)
    a,b=train_test_split(np.arange(len(y)),test_size=6000,stratify=y,random_state=2026)
    screen,_=train_test_split(a,train_size=6000,stratify=y[a],random_state=2026)
    assert not set(a)&set(b) and set(screen)<=set(a)
    return x,y,xt,yt,a,b,screen
