"""Sequential, resumable-by-skipping-completed-run sweep. Use --dry-run before compute."""
import argparse,subprocess,sys,shlex
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--root',default='runs/pilot'); p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct'); p.add_argument('--revision',default='main'); p.add_argument('--seeds',type=int,nargs='+',default=[7,19,42]); p.add_argument('--groups',type=int,nargs='+',default=[2,4,8]); p.add_argument('--steps',type=int,default=50); p.add_argument('--budget',type=int,default=16); p.add_argument('--eval-count',type=int,default=32); p.add_argument('--eval-draws',type=int,default=8); p.add_argument('--max-new',type=int,default=96); p.add_argument('--dry-run',action='store_true'); p.add_argument('--include-components',action='store_true'); a=p.parse_args()
arms=[('uniform','grpo',g) for g in a.groups]
if a.include_components: arms += [('uniform','dr',4),('filter','active-token',4),('pilot','grpo',4),('uniform','active-token',4)]
for policy,loss,g in arms:
    for seed in a.seeds:
        d=Path(a.root)/f'{policy}-{loss}-g{g}-s{seed}'
        cmd=[sys.executable,'-m','run','--out',str(d),'--model',a.model,'--revision',a.revision,'--seed',str(seed),'--group',str(g),'--budget',str(a.budget),'--policy',policy,'--loss',loss,'--steps',str(a.steps),'--eval-count',str(a.eval_count),'--eval-draws',str(a.eval_draws),'--max-new',str(a.max_new),'--save-rollouts']
        print(shlex.join(cmd),flush=True)
        if not a.dry_run:
            if d.exists():
                if (d/'adapter').exists() and (d/'eval.jsonl').exists() and '"stage": "final"' in (d/'eval.jsonl').read_text(): continue
                raise SystemExit(f'Incomplete run at {d}; move it aside before resuming')
            subprocess.run(cmd,check=True)
