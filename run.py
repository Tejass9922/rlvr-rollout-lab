"""Single GPU on-policy LoRA training and held-out evaluation. No vLLM required."""
import argparse, json, random, time, itertools, platform, subprocess
from pathlib import Path
from dataclasses import asdict
from task import splits, verify, solution_families
from core import Rollout, Group, collect, advantages, summarize

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct'); p.add_argument('--revision',default='main')
    p.add_argument('--seed',type=int,default=7); p.add_argument('--group',type=int,default=4); p.add_argument('--budget',type=int,default=16)
    p.add_argument('--policy',choices=['uniform','filter','pilot'],default='uniform'); p.add_argument('--loss',choices=['grpo','dr','active-token'],default='grpo')
    p.add_argument('--steps',type=int,default=20); p.add_argument('--max-new',type=int,default=96); p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--eval-draws',type=int,default=8); p.add_argument('--eval-count',type=int,default=32); p.add_argument('--eval-split',choices=['dev','test','ood'],default='dev'); p.add_argument('--eval-only',action='store_true'); p.add_argument('--adapter'); p.add_argument('--out',required=True)
    p.add_argument('--generation-batch',type=int,default=2); p.add_argument('--temperature',type=float,default=1.0); p.add_argument('--save-rollouts',action='store_true')
    a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    import torch, transformers, peft
    from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
    from peft import LoraConfig,get_peft_model,PeftModel
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required')
    set_seed(a.seed); rng=random.Random(a.seed); data=splits(); dev='cuda'
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision)
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.revision,torch_dtype=dtype).to(dev)
    revision=getattr(model.config,'_commit_hash',None)
    if a.adapter: model=PeftModel.from_pretrained(model,a.adapter,is_trainable=not a.eval_only)
    else: model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM',lora_dropout=0.0))
    model.eval(); opt=torch.optim.AdamW((v for v in model.parameters() if v.requires_grad),lr=a.lr) if not a.eval_only else None
    def encode(problem):
        prompt=tok.apply_chat_template([{'role':'user','content':problem.prompt}],tokenize=False,add_generation_prompt=True)
        return tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids.to(dev)
    def sample(problem,n):
        ids=encode(problem); rows=[]
        with torch.no_grad():
            for start in range(0,n,a.generation_batch):
                seq=model.generate(ids,do_sample=True,temperature=a.temperature,top_p=1.0,top_k=0,num_return_sequences=min(a.generation_batch,n-start),max_new_tokens=a.max_new,pad_token_id=tok.pad_token_id or tok.eos_token_id,use_cache=True)
                for row in seq[:,ids.shape[1]:].tolist():
                    # Include first EOS, exclude generated batch padding after it.
                    eos=model.generation_config.eos_token_id or tok.eos_token_id
                    eos={eos} if isinstance(eos,int) else set(eos)
                    cut=next((i+1 for i,t in enumerate(row) if t in eos),len(row)); row=row[:cut]
                    text=tok.decode(row,skip_special_tokens=True); reward,family=verify(text,problem)
                    rows.append(Rollout(row,reward,family,text))
        return rows
    def emit(name,obj):
        with (out/name).open('a') as f: f.write(json.dumps(obj)+'\n')
    meta=vars(a)|{'resolved_revision':revision,'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'gpu':torch.cuda.get_device_name(),'vram_bytes':torch.cuda.get_device_properties(0).total_memory,'data_seed':2901,'python':platform.python_version()}
    (out/'config.json').write_text(json.dumps(meta,indent=2)); (out/'pip-freeze.txt').write_text(subprocess.check_output([__import__('sys').executable,'-m','pip','freeze'],text=True))
    def evaluate(label):
        # Independent, fixed evaluation RNG, restores training RNG afterward.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(230017); torch.cuda.manual_seed_all(230017)
            gs=[]
            for problem in data[a.eval_split][:a.eval_count]:
                group=Group(problem,sample(problem,a.eval_draws)); gs.append(group)
                emit('eval-rollouts.jsonl',{'stage':label,'problem':asdict(problem),'rollouts':[asdict(r) for r in group.rows]})
        coverage=sum(len({r.family for r in g.rows if r.reward})/len(solution_families(g.problem)) for g in gs)/len(gs)
        result={'stage':label,'split':a.eval_split,'mean_family_coverage':coverage,**summarize(gs)}; emit('eval.jsonl',result); print(result,flush=True)
    evaluate('initial'); torch.cuda.reset_peak_memory_stats()
    if a.eval_only: return
    train=data['train']; order=[]
    def prompt_stream():
        while True:
            indices=list(range(len(train))); rng.shuffle(indices)
            for i in indices: yield train[i]
    stream=prompt_stream(); cumulative=0
    for step in range(1,a.steps+1):
        t=time.perf_counter()
        def logged_sample(problem,n):
            rows=sample(problem,n)
            if a.save_rollouts: emit('all-sampled.jsonl',{'step':step,'problem':asdict(problem),'rollouts':[asdict(r) for r in rows]})
            return rows
        gs,raw=collect(stream,logged_sample,a.budget,a.group,a.policy)
        generated_tokens=sum(len(r.tokens) for r in raw); cumulative+=generated_tokens
        opt.zero_grad(set_to_none=True); loss_sum=0.0; active=0
        active_tokens=sum(len(r.tokens) for g in gs if g.mixed for r in g.rows)
        # Single full on-policy gradient update: old/current ratio=1 at gradient evaluation.
        # No KL or clipping; these are controlled loss components, not full paper recipes.
        for group in gs:
            adv=advantages([r.reward for r in group.rows],normalize=a.loss!='dr')
            if a.save_rollouts: emit('train-rollouts.jsonl',{'step':step,'problem':asdict(group.problem),'rollouts':[asdict(r) for r in group.rows]})
            if not group.mixed: continue
            ids=encode(group.problem)
            for r,weight in zip(group.rows,adv):
                if not weight or not r.tokens: continue
                completion=torch.tensor([r.tokens],device=dev); full=torch.cat([ids,completion],dim=1)
                logits=model(full,use_cache=False).logits[:,ids.shape[1]-1:-1,:].float()
                lp=torch.log_softmax(logits,dim=-1).gather(-1,completion.unsqueeze(-1)).squeeze(-1)
                denom=(len(r.tokens)*a.budget if a.loss=='grpo' else a.max_new*a.budget if a.loss=='dr' else max(1,active_tokens))
                loss=-weight*lp.sum()/denom; loss.backward(); loss_sum+=loss.item(); active+=1
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)) if active else 0.0
        if active: opt.step()
        torch.cuda.synchronize(); metrics={'step':step,'generated_responses':len(raw),'generated_tokens':generated_tokens,'cumulative_generated_tokens':cumulative,'sample_reward':sum(r.reward for r in raw)/len(raw),'selected_groups':len(gs),'mixed_groups':sum(g.mixed for g in gs),'active_responses':active,'active_tokens':active_tokens,'loss':loss_sum,'grad_norm':norm,'seconds':time.perf_counter()-t,'peak_vram_bytes':torch.cuda.max_memory_allocated()}
        emit('train.jsonl',metrics); print(metrics,flush=True)
    model.save_pretrained(out/'adapter'); tok.save_pretrained(out/'adapter'); evaluate('final')
if __name__=='__main__': main()
