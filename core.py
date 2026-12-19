"""Allocation policies, exact response accounting, and evaluation metrics."""
from dataclasses import dataclass
from math import comb, sqrt
from collections import Counter

@dataclass
class Rollout:
    tokens: list[int]
    reward: int
    family: str | None
    text: str = ''

@dataclass
class Group:
    problem: object
    rows: list[Rollout]
    @property
    def mixed(self): return 0 < sum(r.reward for r in self.rows) < len(self.rows)

def collect(problems, sample, budget, g, policy):
    """All sampled responses count, including rejected pilots. Each update is on-policy.
    pilot: simplified pilot-commit proxy, not authors' exact implementation.
    """
    groups=[]; generated=[]; it=iter(problems)
    def draw(p,n):
        rows=sample(p,n)
        if len(rows)!=n: raise ValueError('wrong sample count')
        generated.extend(rows); return rows
    if g<2 or budget%g: raise ValueError('budget must be a multiple of g >= 2')
    if policy in ('uniform','filter'):
        for _ in range(budget//g):
            p=next(it); rows=draw(p,g); groups.append(Group(p,rows))
        if policy=='filter': groups=[x for x in groups if x.mixed]
    elif policy=='pilot':
        if g<4 or budget%(2*g): raise ValueError('pilot requires g>=4 and budget divisible by 2*g')
        # In each 2G block probe (G/2+1) prompts with 2 draws for even G;
        # spend remaining G-2 on one selected prompt. No uncounted rollouts.
        if g%2: raise ValueError('pilot requires even g')
        for _ in range(budget//(2*g)):
            candidates=[]
            for _ in range(g//2+1):
                p=next(it); candidates.append(Group(p,draw(p,2)))
            # Prefer mixed pilots. Ties in randomized prompt order.
            winner=max(candidates,key=lambda x:x.mixed)
            winner.rows.extend(draw(winner.problem,g-2)); groups.append(winner)
    else: raise ValueError(policy)
    assert len(generated)==budget
    return groups,generated

def advantages(rewards, normalize=True):
    m=sum(rewards)/len(rewards); centered=[r-m for r in rewards]
    std=sqrt(sum(x*x for x in centered)/len(centered))
    return [x/(std+1e-8) for x in centered] if normalize else centered

def pass_at_k(n,c,k):
    if not 1<=k<=n: raise ValueError('invalid k')
    return 1-(comb(n-c,k)/comb(n,k) if n-c>=k else 0)

def summarize(groups):
    if not groups: raise ValueError('empty evaluation')
    return {'prompts':len(groups), 'pass1':sum(sum(r.reward for r in g.rows)/len(g.rows) for g in groups)/len(groups),
            **{f'pass{k}':sum(pass_at_k(len(g.rows),sum(r.reward for r in g.rows),k) for g in groups)/len(groups) for k in (2,4,8,16) if min(len(g.rows) for g in groups)>=k},
            'mixed_fraction':sum(g.mixed for g in groups)/len(groups),
            'mean_correct_families':sum(len({r.family for r in g.rows if r.reward}) for g in groups)/len(groups),
            'mean_correct_draws':sum(sum(r.reward for r in g.rows) for g in groups)/len(groups)}
