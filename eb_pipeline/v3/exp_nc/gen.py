import base64,json,os
H=os.path.dirname(os.path.abspath(__file__))+'/'; n='siclink-enc-nc-1'; fs={f:base64.b64encode(open(H+f,'rb').read()).decode() for f in ('v10parts.py','nc.py')}
src='# SiClink: held-out test of a public contrastive decoder (private). Contains parts of shipeixing/siclink-v10 (Apache-2.0). Self-contained.\nimport base64,os,sys,subprocess\nFS='+repr(fs)+"\nD='/tmp/sicsrc/'; os.makedirs(D,exist_ok=True)\nfor k,v in FS.items(): open(D+k,'wb').write(base64.b64decode(v))\nr=subprocess.run([sys.executable,D+'nc.py','main','/kaggle/working'])\nif r.returncode: raise SystemExit(r.returncode)\n"
p={"slug":"heyyousum/"+n,"newTitle":n,"text":src,"language":"python","kernelType":"script","isPrivate":True,"enableGpu":True,"enableInternet":False,"datasetDataSources":[],"competitionDataSources":["siclink-mouse-visual-reconstruction-bci-challenge"],"kernelDataSources":[],"categoryIds":[]}
json.dump(p,open(H+'build/push.json','w')); print(len(src))
