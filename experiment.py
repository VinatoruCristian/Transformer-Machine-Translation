import torch, random, re, csv, io, zipfile, urllib.request, hashlib, copy, math
from pathlib import Path
from collections import Counter
from torch import nn
from sacrebleu.metrics import BLEU
import matplotlib.pyplot as plt
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
# Date
def tokens(s):
    return re.findall(r"\w+|[^\w\s]",s.lower().replace("’","'"))
archive=Path('fra.zip')
if not archive.exists():
    urllib.request.urlretrieve('https://www.manythings.org/anki/fra-eng.zip',archive)
print(hashlib.sha256(archive.read_bytes()).hexdigest())
pairs={}
with zipfile.ZipFile(archive).open('fra.txt') as f:
    for line in io.TextIOWrapper(f, encoding='utf8'):
        a,b,credit=line.strip().split('\t',2)
        x,y=tuple(tokens(a)),tuple(tokens(b))
        if 3<=len(x)<=6 and len(y)<=8 and x[-1]=='.' and y[-1]=='.':
            pairs.setdefault(x,(y,credit))
rows=list(pairs.items())
random.Random(42).shuffle(rows)
# Restricție de domeniu pe baza unui lot pilot separat
pilot=rows[:20000]
keep=[set(w for w,n in Counter(w for x,(y,c) in pilot for w in (x,y)[j]).most_common(k)) for j,k in enumerate([450,650])]
data=[(x,y,c) for x,(y,c) in rows[20000:] if set(x)<=keep[0] and set(y)<=keep[1]][:5000]
print(len(rows),len(data))
def save(name,lines):
    with open(name,'w',encoding='utf8',newline='') as f:
        csv.writer(f,delimiter='\t').writerows(lines)
save('date.tsv',[(i,' '.join(x),' '.join(y),c) for i,(x,y,c) in enumerate(data)])
train=data[:-600]
def vocab(j):
    return ['<pad>','<bos>','<eos>','<unk>']+sorted(set(w for row in train for w in row[j]))
src,tgt=vocab(0),vocab(1)
print(len(src),len(tgt))
def encode(rows,v):
    d={w:i for i,w in enumerate(v)}
    return nn.utils.rnn.pad_sequence([torch.tensor([1]+[d.get(w,3) for w in s]+[2]) for s in rows],batch_first=True)
X,Y=encode([r[0] for r in data],src),encode([r[1] for r in data],tgt)
# Atenție
def attention(q,k,v,mask):
    scores=q@k.transpose(-1,-2)/math.sqrt(q.size(-1))
    weights=scores.masked_fill(mask,-torch.inf).softmax(-1)
    return weights@v,weights
class MHA(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.h=h
        self.layers=nn.ModuleList(nn.Linear(64,64) for _ in range(4))
    def forward(self,x,memory,mask):
        q,k,v=[l(z).reshape(len(x),-1,self.h,64//self.h).transpose(1,2)
               for l,z in zip(self.layers,[x,memory,memory])]
        out,w=attention(q,k,v,mask)
        return self.layers[3](out.transpose(1,2).reshape(x.shape)),w
# Transformer cu un bloc în fiecare parte
class Transformer(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.en,self.fr=[nn.Embedding(len(v),64) for v in (src,tgt)]
        self.pos=nn.Embedding(16,64)
        self.enc,self.dec,self.cross=[MHA(h) for _ in range(3)]
        self.norm=nn.ModuleList(nn.LayerNorm(64) for _ in range(5))
        self.ff,self.gg=[nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,64)) for _ in range(2)]
        self.out=nn.Linear(64,len(tgt))
    def forward(self,x,y):
        pad=(x==0)[:,None,None,:]
        n=y.size(1)
        future=torch.ones(n,n,dtype=torch.bool).triu(1)|(y==0)[:,None,None,:]
        a=self.en(x)+self.pos(torch.arange(x.size(1)))
        a=self.norm[0](a+self.enc(a,a,pad)[0])
        a=self.norm[1](a+self.ff(a))
        b=self.fr(y)+self.pos(torch.arange(n))
        b=self.norm[2](b+self.dec(b,b,future)[0])
        z,w=self.cross(b,a,pad)
        b=self.norm[3](b+z)
        return self.out(self.norm[4](b+self.gg(b))),w
# Antrenare
def loss(model,i):
    logits,_=model(X[i],Y[i,:-1])
    return nn.functional.cross_entropy(logits.flatten(0,1),Y[i,1:].flatten(),ignore_index=0)
@torch.no_grad()
def translate(model,x):
    seq=torch.ones(len(x),1,dtype=torch.long)
    for _ in range(9):
        logits,w=model(x,seq)
        seq=torch.cat([seq,logits[:,-1].argmax(-1,keepdim=True)],1)
    result=[]
    for row in seq[:,1:].tolist():
        result.append(' '.join(tgt[i] for i in row[:row.index(2) if 2 in row else len(row)]))
    return result,w
history=[]
models={}
for h in (1,4):
    torch.manual_seed(42)
    model=Transformer(h)
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    best=float('inf')
    for epoch in range(1,21):
        model.train()
        for i in torch.randperm(len(train)).split(128):
            opt.zero_grad()
            l=loss(model,i)
            l.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val=loss(model,slice(-600,-300)).item()
        history.append([h,epoch,val])
        if val<best:
            best=val
            models[h]=copy.deepcopy(model)
        print(h,epoch,round(val,4))
    torch.save(dict(state=models[h].state_dict(),src=src,tgt=tgt,h=h),f'model{h}.pt')
save('istoric.tsv',history)
# Test
refs=[' '.join(y) for x,y,c in data[-300:]]
pred={}
for h,m in models.items():
    pred[h],weights=translate(m,X[-300:])
    metric=BLEU(tokenize='none',force=True)
    print(h,sum(p.numel() for p in m.parameters()),metric.corpus_score(pred[h],[refs]),metric.get_signature(),sum(a==b for a,b in zip(pred[h],refs)))
save('test.tsv',[( ' '.join(x),r,a,b) for (x,y,c),r,a,b in zip(data[-300:],refs,pred[1],pred[4])])
# Vizualizare
fig,ax=plt.subplots(figsize=(8,3))
for h,color in [(1,'#153865'),(4,'#008779')]:
    ax.plot(range(1,21),[v for k,e,v in history if k==h],label=f'{h} cap'+('ete' if h==4 else ''),color=color,lw=2)
ax.set(xlabel='Epoca',ylabel='Entropie încrucișată pe validare',xticks=[1,5,10,15,20])
ax.legend()
fig.tight_layout()
fig.savefig('curbe.png',dpi=150)
plt.show()
def demo(sentence):
    words=tokens(sentence)
    if not 1<=len(words)<=6: raise ValueError('Folosește 1–6 tokenuri, inclusiv punctul.')
    if any(w not in src for w in words): print('Cuvinte necunoscute:',set(words)-set(src))
    ans,w=translate(models[4],encode([words],src))
    print(ans[0])
    labels=ans[0].split()
    if not labels: return
    a=w[0,:,:len(labels)].mean(0)
    assert torch.allclose(a.sum(1),torch.ones(len(labels)),atol=1e-5)
    fig,ax=plt.subplots(figsize=(8,3.8))
    ax.imshow(a,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    ax.set_xticks(range(len(words)+2),['BOS']+words+['EOS'])
    ax.set_yticks(range(len(labels)),labels)
    for i,row in enumerate(a):
        for j,v in enumerate(row):
            ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if v>.55 else '#102749')
    fig.tight_layout()
    fig.savefig('atentie.png',dpi=150)
    plt.show()
demo('I like my job.')
