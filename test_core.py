import itertools,random
from task import Problem,verify,splits,solution_families,make_problem
from core import Rollout,Group,collect,advantages,pass_at_k,summarize

def test_verifier():
    p=Problem((2,3,4),14)
    assert verify('<answer>2*(3+4)</answer>',p)==(1,'((3+4)*2)')
    assert verify('<answer>(4+3)*2</answer>',p)[1]=='((3+4)*2)'
    for s in ['<answer>14</answer>','<answer>2**3+4</answer>','<answer>2*(3+4)+0</answer>','<answer>2*(3+4)</answer><answer>14</answer>','<answer>__import__("os")</answer>']:
        assert verify(s,p)==(0,None)

def test_solution_enumeration():
    rng=random.Random(7)
    for _ in range(20):
        p=make_problem(rng,3); fs=solution_families(p); assert fs
        assert all(verify(f'<answer>{s}</answer>',p)==(1,s) for s in fs)

def test_splits():
    d=splits(train=100,dev=10,test=10,ood=10); all_keys=[p.key for ps in d.values() for p in ps]
    assert len(all_keys)==len(set(all_keys)); assert d==splits(train=100,dev=10,test=10,ood=10)

def test_allocation():
    rng=random.Random(7)
    def sample(p,n): return [Rollout([1,2],rng.randrange(2),None) for _ in range(n)]
    for policy,g in itertools.product(['uniform','filter','pilot'],[4,8]):
        groups,raw=collect(itertools.count(),sample,16,g,policy)
        assert len(raw)==16 and all(len(x.rows)==g for x in groups)
        if policy=='filter': assert all(x.mixed for x in groups)

def test_advantage():
    assert advantages([1,1])==[0,0]
    assert advantages([0,1],False)==[-.5,.5]
    assert abs(advantages([0,1])[1]-1)<1e-6
    assert pass_at_k(4,1,2)==.5 and pass_at_k(4,1,4)==1

def test_summary():
    s=summarize([Group(None,[Rollout([1],1,'a'),Rollout([2],0,None)])]); assert s['pass1']==.5 and s['pass2']==1 and s['mean_correct_families']==1
