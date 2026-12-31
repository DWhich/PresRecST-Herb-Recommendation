"""Validate an existing submission using only the Python standard library."""
import csv,hashlib,json,math,argparse
from pathlib import Path
base=Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def require(cond,msg):
    if not cond:
        raise ValueError(msg)
    print("PASS",msg)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.reader(f))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--result",type=Path,default=base/"results/original")
    path=ap.parse_args().result
    csv_file=path/"R9_B.csv"
    submission=read(csv_file)
    test=read(base/"project/data/test.csv")[1:]
    item_ids={int(x[0]) for x in read(base/"project/data/items.csv")[1:]}
    require(submission[0]==["user_id","item_ids"],"columns user_id,item_ids")
    require(len(test)==len(submission)-1==6753,"6753 rows")
    require([x[0] for x in submission[1:]]==[x[0] for x in test] and len(set(x[0] for x in test))==6753,"test users unique and in order")
    for u,v in submission[1:]:
        a=json.loads(v)
        if not (type(a)==list and len(a)==len(set(a))==5 and all(type(k)==int and k in item_ids for k in a)):
            raise ValueError("Invalid prediction for "+u)
    print("PASS 5 unique valid integer herb IDs per user")
    root=base/"results/original"
    saved=json.loads((root/"R9_B.json").read_text(encoding="utf8"))
    report=json.loads((path/"R9_B.json").read_text(encoding="utf8"))
    expected="92a5a57bbedfee375b5bea96a36fe36cbe6bfddcffe67c069c8b234bf6f1c035"
    require(sha(csv_file)==expected==saved["sha256"]==report["sha256"]==sha(root/"R9_B.csv"),"SHA-256 "+expected)
    require(csv_file.read_bytes()==(root/"R9_B.csv").read_bytes(),"byte-for-byte match with original submission")
    require(math.isclose(report["paired"]["f1"],0.2345959860048809,rel_tol=0,abs_tol=1e-12),"local OOF F1@5 = "+str(report["paired"]["f1"]))
    require(report["params"]==saved["params"],"same coefficients")
    def equal(x,y):
        if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
        if isinstance(x,list):return len(x)==len(y) and all(equal(i,j) for i,j in zip(x,y))
        if isinstance(x,float):return math.isclose(x,y,abs_tol=1e-12,rel_tol=0)
        return x==y
    require(equal(report,saved),"JSON metrics match (absolute tolerance 1e-12)")
    print("JSON byte identical:",sha(path/"R9_B.json")==sha(root/"R9_B.json"))
if __name__=="__main__":main()
