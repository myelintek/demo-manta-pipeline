import argparse, csv, datetime as dt, gzip, json, math, os, pathlib, statistics, struct, subprocess, sys, time, urllib.error, urllib.parse, urllib.request
UTC=dt.timezone.utc
def now(): return dt.datetime.now(UTC).isoformat()
def append(path,d):
    with path.open("a",encoding="utf-8") as f: f.write(json.dumps(d)+"\n")
def retry_probe(out):
    marker=out/"retry-marker"
    try:
        with marker.open("x") as f: f.write(now()+"\n")
    except FileExistsError:
        append(out/"retry.jsonl",{"time":now(),"event":"retry_success","expected_exit":0})
        return 0
    append(out/"retry.jsonl",{"time":now(),"event":"intentional_first_failure","expected_exit":42})
    return 42
def train(a,out):
    import torch
    from torch import nn
    if not torch.cuda.is_available(): raise RuntimeError("GPU training requires CUDA")
    if torch.cuda.device_count()!=1: raise RuntimeError("Assign exactly one GPU to this step")
    torch.manual_seed(23)
    data=pathlib.Path(a.data)
    with gzip.open(data/"images.gz","rb") as f:
        im,n,h,w=struct.unpack(">4I",f.read(16)); raw=f.read()
    with gzip.open(data/"labels.gz","rb") as f:
        lm,n2=struct.unpack(">2I",f.read(8)); labels=f.read()
    if (im,lm,n,n2,h,w)!=(2051,2049,2048,2048,28,28) or len(raw)!=n*h*w or len(labels)!=n: raise ValueError("invalid data")
    x=torch.frombuffer(bytearray(raw),dtype=torch.uint8).reshape(n,1,h,w).to("cuda").float().div_(255)
    y=torch.frombuffer(bytearray(labels),dtype=torch.uint8).to("cuda").long()
    model=nn.Sequential(nn.Conv2d(1,8,3),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(8*13*13,10)).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=0.001); ce=nn.CrossEntropyLoss()
    from mlflow_track import track
    with track(out.name, {"model":"fashion-mnist-cnn","sample_count":n,"batch_size":128,"learning_rate":0.001,"gpu_count":1}) as log_metrics:
        start=time.monotonic(); epoch=0
        while time.monotonic()-start<a.seconds:
            epoch+=1
            correct=torch.zeros((),device="cuda"); weighted_loss=torch.zeros((),device="cuda"); seen=0
            for i in torch.randperm(n,device="cuda").split(128):
                opt.zero_grad(set_to_none=True); logits=model(x[i]); loss=ce(logits,y[i]); loss.backward(); opt.step()
                with torch.no_grad():
                    seen+=i.numel(); weighted_loss+=loss.detach()*i.numel(); correct+=(logits.argmax(1)==y[i]).sum()
                if time.monotonic()-start>=a.seconds: break
            metrics={"train_loss":float(weighted_loss.item()/seen),"train_accuracy":float(correct.item()/seen)}
            try:
                g=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True,timeout=5).strip().split(",")
                gpu={"gpu_util_pct":int(g[0]),"gpu_mem_used_mib":int(g[1])}
                append(out/"gpu.jsonl",{"utc":now(),**gpu})
                metrics.update(gpu)
            except (OSError,ValueError,subprocess.SubprocessError):
                pass
            append(out/"training.jsonl",{"epoch":epoch,"loss":metrics["train_loss"],"accuracy":metrics["train_accuracy"],"utc":now(),"gpu":torch.cuda.get_device_name(0)})
            log_metrics(epoch, metrics)
            tmp=out/"checkpoint.pt.tmp"
            torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"epoch":epoch},tmp)
            tmp.replace(out/"checkpoint.pt")
            remaining=min(4,max(0,a.seconds-(time.monotonic()-start)))
            if remaining: time.sleep(remaining)
def probe(a,out):
    endpoint=os.environ.get("NEMOTRON_CHAT_URL","")
    model=os.environ.get("NEMOTRON_MODEL","")
    token=os.environ.get("NEMOTRON_API_KEY","")
    u=urllib.parse.urlparse(endpoint)
    if u.scheme not in ("https","http") or not u.hostname or u.username or u.password or not model:
        raise ValueError("Set NEMOTRON_CHAT_URL and NEMOTRON_MODEL")
    if token and u.scheme!="https" and u.hostname not in ("localhost","127.0.0.1","::1"):
        raise ValueError("Use TLS or a local tunnel for a credentialed request")
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kw): return None
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    body=json.dumps({"model":model,"messages":[{"role":"user","content":"Name one clothing item. Reply with one word."}],"max_tokens":64,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}).encode()
    headers={"Content-Type":"application/json"}
    if token: headers["Authorization"]="Bearer "+token
    start=time.monotonic(); i=0
    while time.monotonic()-start<a.seconds:
        i+=1; ts=now(); t=time.monotonic(); success=False; usage={}; code=None; err=None
        try:
            with op.open(urllib.request.Request(endpoint,body,headers),timeout=8) as r:
                code=r.status; j=json.loads(r.read(1024*1024)); c=j.get("choices",[]); success=bool(c and c[0].get("message",{}).get("content")); usage={k:v for k,v in (j.get("usage") or {}).items() if k in ("prompt_tokens","completion_tokens","total_tokens") and type(v) is int}
                if not success: err="no_completion"
        except urllib.error.HTTPError as e: code=e.code; err="http_error"
        except Exception as e: err=type(e).__name__
        append(out/"inference.jsonl",{"request":i,"utc":ts,"completed_at":now(),"ms":round(1000*(time.monotonic()-t),2),"http":code,"ok":success,"error":err,**usage})
        remaining=min(max(0,a.seconds-(time.monotonic()-start)),max(0,a.interval-(time.monotonic()-t)))
        if remaining: time.sleep(remaining)
def summarize(out):
    def read(name):
        f=out/name
        return [json.loads(x) for x in f.read_text().splitlines()] if f.is_file() else []
    train=read("training.jsonl"); infer=read("inference.jsonl"); retry=read("retry.jsonl")
    lat=sorted(x["ms"] for x in infer if x["ok"])
    overlap=bool(train and any(dt.datetime.fromisoformat(train[0]["utc"])<=dt.datetime.fromisoformat(q["utc"])<=dt.datetime.fromisoformat(train[-1]["utc"]) for q in infer))
    token={k:sum(x[k] for x in infer if k in x) for k in ("prompt_tokens","completion_tokens","total_tokens") if any(k in x for x in infer)}
    r={"run_id":out.name,"training_log_entries":len(train),"checkpoint_exists":(out/"checkpoint.pt").is_file(),"inference_requests":len(infer),"successful_requests":len(lat),"p95_success_latency_ms":lat[math.ceil(len(lat)*.95)-1] if lat else None,"reported_tokens":token or None,"overlap_observed":overlap,"retry_events":[x["event"] for x in retry],"platform_usage_reconciliation":"not_verified","alerts":"not_collected_by_this_script"}
    (out/"summary.json").write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r))
def main():
    p=argparse.ArgumentParser(); p.add_argument("step",choices=["retry-probe","train","infer","report"]); p.add_argument("--out",required=True); p.add_argument("--data",default="data"); p.add_argument("--seconds",type=int,default=150); p.add_argument("--interval",type=float,default=5); a=p.parse_args()
    if not 2<=a.seconds<=240 or a.interval<2: p.error("short-run only: 2-240 seconds; interval >=2 seconds")
    out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.step=="retry-probe": return retry_probe(out)
    if a.step=="train": train(a,out)
    if a.step=="infer": probe(a,out)
    if a.step=="report": summarize(out)
if __name__=="__main__": sys.exit(main())

