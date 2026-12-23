"""Per character: sort its trials of all recordings into five rounds; each round has one predecessor and one successor character. Loopy belief propagation with exact sum over trial-to-round assignments.
F,B: lists per recording, [n_trials=4N, N] LR of (some trial of a precedes / follows this trial), i.e. .2+.2*sum exp(link)"""
import numpy as np,torch,itertools,time; N=2748; n=4*N
PM=torch.tensor(list(itertools.permutations(range(5))))   # PM[p,r]=trial used by round r (4 = unseen)
def run(BWl,FWl,iters=6,ref=(2,3,1,0),eps=.02,damp=.3,CH=48,bs=range(N),ntr=None,pa=None,pc=None):
    """BWl[d][trial,a] evidence that a precedes; FWl[d][trial,c] that c follows (log). returns PA[b,a]=sum over rounds P(pred=a), PC[b,c]; Z[b,d,trial(5),round]"""
    D=len(BWl); bs=torch.as_tensor(list(bs)); OA=torch.empty(len(bs),N); OC=torch.empty(len(bs),N); QA=[];ZZ=[]
    for i in range(0,len(bs),CH):
        b=bs[i:i+CH]; m=len(b); ix=(4*b[:,None]+torch.arange(4)).flatten(); one=torch.ones(m,D,1,N)
        f=torch.cat([torch.stack([BWl[d][ix].view(m,4,N).float().exp() for d in range(D)],1),one],2); g=torch.cat([torch.stack([FWl[d][ix].view(m,4,N).float().exp() for d in range(D)],1),one],2)   # [m,D,5,N]
        mA=torch.zeros(m,D,5,N); mC=torch.zeros(m,D,5,N); R=ref[0]; mA[:,R]=f[:,R].log(); mC[:,R]=g[:,R].log(); 
        prA=torch.full((m,1,N),-np.log(N)) if pa is None else pa[b][:,None]; prC=torch.full((m,1,N),-np.log(N)) if pc is None else pc[b][:,None]
        prA=prA.clone(); prC=prC.clone(); prA[torch.arange(m),0,b]=-30; prC[torch.arange(m),0,b]=-30
        soft=lambda x:(1-eps)*torch.softmax(x,-1)
        for it in range(iters):
            for d in ([x for x in ref if x<D]+[x for x in range(D) if x not in ref]):
                qa=soft(mA.sum(1)-mA[:,d]+prA); qc=soft(mC.sum(1)-mC[:,d]+prC)         # [m,5r,N]
                wa=torch.einsum('mjn,mrn->mjr',f[:,d],qa)+eps; wc=torch.einsum('mjn,mrn->mjr',g[:,d],qc)+eps; w=(wa*wc).clamp(min=1e-6)
                lw=w.log(); t=torch.stack([lw[:,PM[:,r],r] for r in range(5)],-1); pt=torch.softmax(t.sum(-1),1)     # [m,120]
                cA=torch.zeros(m,5,5)   # posterior of trial j in round r
                for r in range(5): cA[:,:,r].index_add_(1,PM[:,r],pt)
                ca=cA/wa; cc=cA/wc
                na=torch.einsum('mjr,mjn->mrn',ca/ca.sum(1,keepdim=True),f[:,d]).log(); nc=torch.einsum('mjr,mjn->mrn',cc/cc.sum(1,keepdim=True),g[:,d]).log()
                k=0 if it==0 and d!=R else damp; mA[:,d]=k*mA[:,d]+(1-k)*na; mC[:,d]=k*mC[:,d]+(1-k)*nc
        qa=soft(mA.sum(1)+prA); qc=soft(mC.sum(1)+prC); OA[i:i+CH]=qa.sum(1); OC[i:i+CH]=qc.sum(1)
    return OA,OC
if __name__=='__main__':
    from chain import loadL,fold; torch.set_num_threads(4); t0=time.time(); FW,BW=fold(loadL()); print('loaded',f'{time.time()-t0:.0f}s',flush=True); g_=torch.Generator().manual_seed(3); sub=torch.randperm(N,generator=g_)[:480]
    sa=[torch.randperm(N,generator=g_) for _ in FW]; sc=[torch.randperm(N,generator=g_) for _ in FW]; ix=(4*sub[:,None]+torch.arange(4)).flatten()
    S=torch.tensor(np.load('S8n.npy')); P=torch.sigmoid(S+np.log(5/N)); P.fill_diagonal_(0); tab=lambda p:[(p>t).sum().item() for t in(.5,.9,.99,.999)]
    print('subset of 480 characters. independent-pair method: predecessors',tab(P[:,sub]),'successors',tab(P[sub]))
    for it in(1,3,6): a,c=run(BW,FW,it,bs=sub.tolist()); print('rounds model, iterations',it,'predecessors >.5/.9/.99/.999',tab(a),'successors',tab(c),f'{time.time()-t0:.0f}s',flush=True)
    def sm(X,p): Y=[]; 
    B2=[];F2=[]
    for d in range(8): x=BW[d].clone(); x[ix]=BW[d][ix][:,sa[d]]; B2.append(x); y=FW[d].clone(); y[ix]=FW[d][ix][:,sc[d]]; F2.append(y)
    a,c=run(B2,F2,6,bs=sub.tolist()); print('SCRAMBLED, iterations 6',tab(a),tab(c),f'{time.time()-t0:.0f}s')
