# how many trials limit Task 2? accuracy of the existing 6-net ensemble by number of nets, to see whether more seeds still help
import sys; m=sys.argv[1]; sys.argv=['c2n.py',m]
src=open('/home/user/work/exp_gaze/c2n.py').read(); exec(src.split("\nA={")[0])
Z=[torch.tensor(np.load(f)['gaze'].astype(np.float32)) for f in fs]
for n in(1,2,4,6):
    r=[]
    for s in range(0,6,n):
        if s+n<=6: q=c0(sum(Z[s:s+n])/n); C,w=cf([q]); r.append((nll(C),(C.argmax(1)==torch.arange(2748)).float().mean().item()))
    q=c0(sum(Z[:n])/n); C,w=cf([g,H,q]); a=DC.decide(C.numpy().astype(np.float32),G,mode='mbr_hung',T=1.0,U=U)['assign']; print(m,n,'nets alone nll %.4f top1 %.4f'%tuple(np.mean(r,0)),'| blend nll %.4f OCF %.2f'%(nll(C),U[a,I].mean()),flush=True)
