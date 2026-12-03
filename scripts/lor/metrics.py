import re
t=open("/root/train.log").read()
def f(k): return [float(x) for x in re.findall(r"'"+re.escape(k)+r"': '(-?[0-9.e+-]+)'",t)]
ks=["reward","completions/clipped_ratio","completions/mean_length","entropy","kl","grad_norm"]
d={k:f(k) for k in ks}
n=len(d["reward"])
for i in range(0,n,10):
    print(i+1, "  ".join("%s=%.3f"%(k.split("/")[-1],sum(v[i:i+10])/max(1,len(v[i:i+10]))) for k,v in d.items() if v))
