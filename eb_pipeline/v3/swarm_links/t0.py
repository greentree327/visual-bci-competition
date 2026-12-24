import sys; sys.argv=['x','mice1']; exec(open('tr.py').read().split("if __name__")[0]); FX,FY=('xr','xm','xraw'),('yr','yraw')
for s in (4,1):
    for ck in ('old','none'): Sess('mice1',s,FX,FY,ck=ck)
    Sess('mice1',s,FX,FY,shuf=1)
