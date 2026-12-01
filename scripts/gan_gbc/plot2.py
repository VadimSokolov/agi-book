import json,glob,numpy as np,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import chi2
R={m:[json.load(open(f)) for f in sorted(glob.glob(f'res_{m}_*.json'))] for m in ['gbc','gbcL','gan']}
Y0=['0.5','1.0','2.0','3.0']
out={}
for m in R:
    ks=np.array([[r[y][0] for y in Y0] for r in R[m]]); w=np.array([[r[y][1] for y in Y0] for r in R[m]]); fp=np.array([[r[y][2] for y in Y0] for r in R[m]])
    ranks=np.concatenate([r['ranks'] for r in R[m]]); pit=np.array([np.array(r['ranks'])/200 for r in R[m]])
    cov=np.mean([np.mean((p>0.05)&(p<0.95)) for p in pit]); cov50=np.mean([np.mean((p>0.25)&(p<0.75)) for p in pit])
    # chi2 uniformity per seed, 20 bins
    pv=[]
    for r in R[m]:
        h=np.histogram(r['ranks'],bins=20,range=(0,201))[0]; e=len(r['ranks'])/20; pv.append(1-chi2.cdf(((h-e)**2/e).sum(),19))
    out[m]=dict(n=len(R[m]),ks_mean=ks.mean(0).round(3).tolist(),ks_sd=ks.std(0).round(3).tolist(),w_mean=w.mean(0).round(3).tolist(),
                fp_min=fp.min(0).round(3).tolist(),fp_max=fp.max(0).round(3).tolist(),chi=round(float(np.mean([((np.histogram(r['ranks'],bins=20,range=(0,201))[0]-150)**2/150).sum() for r in R[m]])),1),cov90=round(cov,3),cov50=round(cov50,3),pv=np.round(pv,4).tolist(),
                ks_all=ks.round(3).tolist())
print({m:{k:v for k,v in out[m].items() if k!='ks_all'} for m in out})
json.dump(out,open('summary.json','w'))
# figure 1: KS by y0 with seeds
fig,ax=plt.subplots(figsize=(5,3))
x=np.arange(4)
NM={'gbc':'GBC, 6000 steps','gbcL':'GBC, 18000 steps (equal time)','gan':'Conditional GAN, 6000 steps'}
for m,c,o in [('gbc','#9bb7dd',-0.12),('gbcL','#2f5d9e',0),('gan','#c0504d',0.12)]:
    ks=np.array(out[m]['ks_all'])
    for row in ks: ax.plot(x+o,row,'o',color=c,alpha=.5,ms=4)
    ax.plot(x+o,ks.mean(0),'-',color=c,lw=2,label=NM[m])
ax.set_xticks(x); ax.set_xticklabels([r'$y_0=$'+y for y in Y0]); ax.set_ylabel('KS distance to exact posterior'); ax.legend(frameon=False,fontsize=7); plt.tight_layout(); plt.savefig('ks_seeds.pdf')
# figure 2: SBC rank histograms
fig,ax=plt.subplots(1,3,figsize=(10,2.7),sharey=True)
for A,m,c in [(ax[0],'gbc','#9bb7dd'),(ax[1],'gbcL','#2f5d9e'),(ax[2],'gan','#c0504d')]:
    r=np.concatenate([x['ranks'] for x in R[m]]); A.hist(r,bins=20,range=(0,201),color=c,alpha=.7); A.axhline(len(r)/20,color='k',lw=1)
    A.set_title(NM[m],fontsize=9); A.set_xlabel(r'rank of true $\theta$ among 200 draws')
plt.tight_layout(); plt.savefig('sbc.pdf')
# figure 3: draws at y0=2 for all seeds overlaid
g=np.linspace(-3,3,1000); p=np.exp(-g**2/2-(2-g**2)**2/0.5); p/=p.sum()*(g[1]-g[0])
fig,ax=plt.subplots(1,2,figsize=(8,2.8),sharey=True)
for A,m,c in [(ax[0],'gbcL','#2f5d9e'),(ax[1],'gan','#c0504d')]:
    for f in sorted(glob.glob(f'draws_{m}_*.npy')):
        s=np.load(f); h,e=np.histogram(s,bins=80,range=(-3,3),density=True); A.step(e[:-1],h,where='post',color=c,alpha=.6,lw=1)
    A.plot(g,p,'k',lw=1.5); A.set_title({'gbcL':'GBC','gan':'Conditional GAN'}[m]+r', five seeds, $y_0=2$'); A.set_xlabel(r'$\theta$')
plt.tight_layout(); plt.savefig('bimodal_seeds.pdf')
