import torch, torch.nn as nn, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
torch.manual_seed(0); np.random.seed(0)
N=200000
def sim(n):
    th=torch.randn(n,1); y=th**2+0.5*torch.randn(n,1); return th,y
def mlp(i,o,h=64): return nn.Sequential(nn.Linear(i,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,o))
# GBC: theta = G(y,tau), check loss
G=mlp(2,1); opt=torch.optim.Adam(G.parameters(),1e-3)
for it in range(6000):
    th,y=sim(1024); tau=torch.rand(1024,1)
    u=th-G(torch.cat([y,tau],1)); loss=torch.mean(u*(tau-(u<0).float()))
    opt.zero_grad(); loss.backward(); opt.step()
# cGAN
Gg=mlp(2,1); D=nn.Sequential(mlp(2,1),nn.Sigmoid())
og=torch.optim.Adam(Gg.parameters(),2e-4,betas=(0.5,0.999)); od=torch.optim.Adam(D.parameters(),2e-4,betas=(0.5,0.999))
bce=nn.BCELoss()
for it in range(6000):
    th,y=sim(1024); z=torch.randn(1024,1)
    fake=Gg(torch.cat([y,z],1))
    ld=bce(D(torch.cat([th,y],1)),torch.ones(1024,1))+bce(D(torch.cat([fake.detach(),y],1)),torch.zeros(1024,1))
    od.zero_grad(); ld.backward(); od.step()
    lg=bce(D(torch.cat([fake,y],1)),torch.ones(1024,1))
    og.zero_grad(); lg.backward(); og.step()
y0=2.0; M=20000
with torch.no_grad():
    a=G(torch.cat([torch.full((M,1),y0),torch.rand(M,1)],1)).numpy().ravel()
    b=Gg(torch.cat([torch.full((M,1),y0),torch.randn(M,1)],1)).numpy().ravel()
g=np.linspace(-3,3,1000); p=np.exp(-g**2/2-(y0-g**2)**2/(2*0.25)); p/=p.sum()*(g[1]-g[0])
cdf=np.cumsum(p)*(g[1]-g[0])
def ks(s): s=np.sort(s); return np.max(np.abs(np.interp(s,g,cdf)-np.arange(1,len(s)+1)/len(s)))
print("KS gbc",ks(a),"KS gan",ks(b)); print("frac pos gbc",(a>0).mean(),"gan",(b>0).mean())
fig,ax=plt.subplots(1,2,figsize=(8,3),sharey=True)
for A,s,t in [(ax[0],a,'GBC (quantile loss)'),(ax[1],b,'Conditional GAN')]:
    A.hist(s,bins=80,density=True,color='#4a7ab5',alpha=.6); A.plot(g,p,'k',lw=1.5); A.set_title(t); A.set_xlim(-3,3); A.set_xlabel(r'$\theta$')
plt.tight_layout(); plt.savefig('bimodal.pdf')
# quantile map plot
with torch.no_grad():
    tt=torch.linspace(0.001,0.999,400).view(-1,1); q=G(torch.cat([torch.full_like(tt,y0),tt],1)).numpy().ravel()
qex=np.interp(tt.numpy().ravel(),cdf,g)
plt.figure(figsize=(4,3)); plt.plot(tt,qex,'k',label='exact'); plt.plot(tt,q,linestyle='dashed',color='#c0504d',label='GBC'); plt.xlabel(r'$\tau$'); plt.ylabel(r'$G(y_0,\tau)$'); plt.legend(); plt.tight_layout(); plt.savefig('qmap.pdf')
