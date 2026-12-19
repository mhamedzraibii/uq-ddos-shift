"""Synthetic CSVs with CIC-IDS2017 file names, column quirks and labels (smoke test only)."""
import numpy as np, pandas as pd, sys, os
out=sys.argv[1]; rng=np.random.default_rng(0)
files={"Monday-WorkingHours.pcap_ISCX.csv":{"BENIGN":4000},
 "Tuesday-WorkingHours.pcap_ISCX.csv":{"BENIGN":3000,"FTP-Patator":200},
 "Wednesday-workingHours.pcap_ISCX.csv":{"BENIGN":3000,"DoS Hulk":1500,"DoS GoldenEye":400,"DoS slowloris":200,"DoS Slowhttptest":200},
 "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv":{"BENIGN":2000},
 "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv":{"BENIGN":2000,"DDoS":1500}}
centers={"BENIGN":0,"DoS Hulk":2.5,"DoS GoldenEye":3,"DoS slowloris":1.8,"DoS Slowhttptest":2,"DDoS":2.2,"FTP-Patator":4}
for f,c in files.items():
    parts=[]
    for lab,n in c.items():
        X=rng.normal(centers[lab]+rng.normal(0,.3,12),1.3,(n,12))
        d=pd.DataFrame(X,columns=[f" Feat {i}" for i in range(12)])
        d[" Destination Port"]=rng.integers(0,1000,n); d[" Constant"]=0
        d[" Label"]=lab; parts.append(d)
    d=pd.concat(parts).sample(frac=1,random_state=1)
    d.iloc[::97, 2]=np.inf
    d.to_csv(os.path.join(out,f),index=False)
