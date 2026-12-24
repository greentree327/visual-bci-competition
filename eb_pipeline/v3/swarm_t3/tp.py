import resource,time,sys; A=sys.argv[1:]; t=time.time()
from prepreal import *
D=pieces(A[0],int(A[1])); print('peak %.2f'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),time.time()-t,{k:(v.shape,float(v.float().max())) for k,v in D.items() if k!='R'})
