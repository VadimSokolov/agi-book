import torch, torch.nn as nn, numpy as np, json, time
torch.set_num_threads(1)
import sys
def sim(n):
    th=torch.randn(n,1); y=th**2+0.5*torch.randn(n,1); return th,y
def mlp(i,o,h=64): return nn.Sequential(nn.Linear(i,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,o))
def train_gbc(seed,steps=18000):
    torch.manual_seed(seed); G=mlp(2,1); opt=torch.optim.Adam(G.parameters(),1e-3)
    for it in range(steps):
        th,y=sim(1024); tau=torch.rand(1024,1)
        u=th-G(torch.cat([y,tau],1)); loss=torch.mean(u*(tau-(u<0).float()))
        opt.zero_grad(); loss.backward(); opt.step()
    return lambda y,n: G(torch.cat([y,torch.rand(n,1)],1))
def train_gan(seed,steps=6000):
    torch.manual_seed(seed); Gg=mlp(2,1); D=mlp(2,1)
    og=torch.optim.Adam(Gg.parameters(),2e-4,betas=(0.5,0.999)); od=torch.optim.Adam(D.parameters(),2e-4,betas=(0.5,0.999))
    bce=nn.BCEWithLogitsLoss(); one=torch.ones(1024,1); zero=torch.zeros(1024,1)
    for it in range(steps):
        th,y=sim(1024); fake=Gg(torch.cat([y,torch.randn(1024,1)],1))
        ld=bce(D(torch.cat([th,y],1)),one)+bce(D(torch.cat([fake.detach(),y],1)),zero)
        od.zero_grad(); ld.backward(); od.step()
        lg=bce(D(torch.cat([fake,y],1)),one); og.zero_grad(); lg.backward(); og.step()
    return lambda y,n: Gg(torch.cat([y,torch.randn(n,1)],1))
g=np.linspace(-4,4,4000); dg=g[1]-g[0]
def exact(y0):
    lp=-g**2/2-(y0-g**2)**2/(2*0.25); p=np.exp(lp-lp.max()); p/=p.sum()*dg; return p,np.cumsum(p)*dg
def metrics(samp,y0):
    p,cdf=exact(y0); s=np.sort(samp); n=len(s)
    ks=np.max(np.abs(np.interp(s,g,cdf)-np.arange(1,n+1)/n))
    q=np.interp((np.arange(n)+.5)/n,cdf,g); w1=np.mean(np.abs(s-q))
    return ks,w1,(samp>0).mean()
Y0=[0.5,1.0,2.0,3.0]; M=20000
for job in sys.argv[1:]:
    name,sd=job.split(':'); sd=int(sd); tr={'gbc':train_gbc,'gan':train_gan}[name]
    t=time.time(); f=tr(sd); row={}
    with torch.no_grad():
        for y0 in Y0:
            s_=f(torch.full((M,1),y0),M).numpy().ravel(); row[str(y0)]=list(map(float,metrics(s_,y0)))
            if y0==2.0: np.save(f'draws_{name}L_{sd}.npy',s_)
        th,y=sim(3000); L=200
        d=f(y.repeat_interleave(L,0),3000*L).view(3000,L)
        row['ranks']=(d<th).sum(1).numpy().tolist()
    json.dump(row,open(f'res_{name}L_{sd}.json','w')); print(name,sd,round(time.time()-t),{k:v for k,v in row.items() if k!='ranks'},flush=True)
