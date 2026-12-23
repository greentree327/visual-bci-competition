# Task 2 blend with gaze and the 0-40 ms fingerprint (k = 6 for mice1; k = 3 shown too)
src=open('/home/user/work/exp_gaze/c2.py').read(); exec(src.split('\nb=None')[0]); F={k:torch.tensor(np.load(f'/home/user/work/exp_prev/fp_{m}.npz')[f'T2_{k}'].astype(np.float32)) for k in(3,6)}
for n in ('current','g1.5','g1.5s'): A[n+' + early3']=A[n]+[F[3]]; A[n+' + early6']=A[n]+[F[6]]
exec('b=None'+src.split('\nb=None')[1])
