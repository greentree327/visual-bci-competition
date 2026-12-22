import base64,json,sys,os
H=os.path.dirname(os.path.abspath(__file__))+'/'; n='siclink-enc-syn-3'; fs={f:base64.b64encode(open(H+f,'rb').read()).decode() for f in ('klib.py','dec.py','syn3.py','emb.npz')}
src='# SiClink decoder, Task 3 proxy and production (private). Self-contained.\nimport base64,os,sys,subprocess\nFS='+repr(fs)+"\nD='/tmp/sicsrc/'; os.makedirs(D,exist_ok=True)\nfor k,v in FS.items(): open(D+k,'wb').write(base64.b64decode(v))\nr=subprocess.run([sys.executable,D+'syn3.py','main'])\nif r.returncode: raise SystemExit(r.returncode)\n"
p={"slug":"heyyousum/"+n,"newTitle":n,"text":src,"language":"python","kernelType":"script","isPrivate":True,"enableGpu":True,"enableInternet":False,"datasetDataSources":[],"competitionDataSources":["siclink-mouse-visual-reconstruction-bci-challenge"],"kernelDataSources":[],"categoryIds":[]}
assert len(src)<990000; json.dump(p,open(H+'build/push3.json','w')); print(len(src))
