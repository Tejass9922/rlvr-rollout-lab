"""Summarize paired initial/final per-prompt outcomes and seed-level effects."""
import argparse,json,statistics,csv
from pathlib import Path
from task import Problem,solution_families
from core import pass_at_k

def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def per_prompt(path):
    result={}
    for row in read(path):
        p=Problem(tuple(row['problem']['numbers']),row['problem']['target']); rs=row['rollouts']; n=len(rs); c=sum(r['reward'] for r in rs); fam={r['family'] for r in rs if r['reward']}; total=len(solution_families(p));
        result[(row['stage'],p.key)]={'pass1':c/n, 'pass8':pass_at_k(n,c,8) if n>=8 else None,'families':len(fam),'coverage':len(fam)/total,'conditional_diversity':len(fam)/c if c else None,'solution_count':total}
    return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('runs'); ap.add_argument('--out',default='summary.csv'); a=ap.parse_args(); rows=[]; paired=[]
    for config in sorted(Path(a.runs).glob('*/config.json')):
        d=config.parent; m=json.loads(config.read_text()); ev=read(d/'eval.jsonl'); tr=read(d/'train.jsonl') if (d/'train.jsonl').exists() else []
        if not tr or len(ev)<2 or ev[-1]['stage']!='final': continue
        start,end=ev[0],ev[-1]; row={'run':d.name,**{k:m[k] for k in ('model','seed','policy','loss','group','budget','eval_split')}, 'tokens':sum(x['generated_tokens'] for x in tr),'responses':sum(x['generated_responses'] for x in tr),'seconds':sum(x['seconds'] for x in tr),'mixed_per_1000_tokens':1000*sum(x['mixed_groups'] for x in tr)/max(1,sum(x['generated_tokens'] for x in tr))}
        for k in ('pass1','pass8','mean_correct_families','mean_family_coverage'):
            if k in end: row['delta_'+k]=end[k]-start[k]
        rows.append(row)
        vals=per_prompt(d/'eval-rollouts.jsonl')
        for (stage,key),initial in vals.items():
            if stage!='initial' or ('final',key) not in vals: continue
            final=vals['final',key]; paired.append({'run':d.name,'seed':m['seed'],'policy':m['policy'],'group':m['group'],'prompt':str(key),'solution_count':initial['solution_count'],'initial_pass1':initial['pass1'],'delta_pass1':final['pass1']-initial['pass1'],'delta_coverage':final['coverage']-initial['coverage'],'delta_pass8':final['pass8']-initial['pass8'] if initial['pass8'] is not None else None,'initial_conditional_diversity':initial['conditional_diversity'],'final_conditional_diversity':final['conditional_diversity']})
    if not rows: raise SystemExit('No completed training runs found')
    def write(path,items):
        keys=list(dict.fromkeys(k for r in items for k in r))
        with open(path,'w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader(); writer.writerows(items)
    write(a.out,rows); write(str(Path(a.out).with_suffix(''))+'-prompts.csv',paired)
    groups={}
    for r in rows: groups.setdefault((r['model'],r['policy'],r['loss'],r['group'],r['budget'],r['eval_split']),[]).append(r)
    for k,rs in groups.items():
        v=[r['delta_pass1'] for r in rs]; print(k,'n=',len(v),'mean Δpass1=',round(statistics.mean(v),4),'seed sd=',round(statistics.stdev(v),4) if len(v)>1 else 'NA')
if __name__=='__main__': main()
