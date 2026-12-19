"""Contamination-resistant, exact-arithmetic Countdown task."""
import ast, random, re
from fractions import Fraction
from dataclasses import dataclass
from collections import Counter

@dataclass(frozen=True)
class Problem:
    numbers: tuple[int, ...]
    target: int
    @property
    def key(self): return (tuple(sorted(self.numbers)), self.target)
    @property
    def prompt(self):
        return f'Use each of {list(self.numbers)} exactly once with +, -, *, / and parentheses to obtain {self.target}. Return only the arithmetic expression inside <answer>...</answer>. No equals sign.'

def make_problem(rng, n=3):
    while True:
        nums = [rng.randint(1, 12) for _ in range(n)]
        vals = [Fraction(x) for x in nums]
        while len(vals) > 1:
            a = vals.pop(rng.randrange(len(vals))); b = vals.pop(rng.randrange(len(vals)))
            op = rng.choice(['+', '-', '*', '/'] if b else ['+', '-', '*'])
            vals.append({'+':lambda:a+b, '-':lambda:a-b, '*':lambda:a*b, '/':lambda:a/b}[op]())
        if vals[0].denominator == 1 and 1 <= vals[0] <= 200:
            return Problem(tuple(sorted(nums)), int(vals[0]))

def splits(seed=2901, train=2048, dev=64, test=128, ood=128):
    rng=random.Random(seed); seen=set(); result={}
    for name,count,n in [('train',train,3),('dev',dev,3),('test',test,3),('ood',ood,4)]:
        rows=[]
        while len(rows)<count:
            p=make_problem(rng,n)
            if p.key not in seen: seen.add(p.key); rows.append(p)
        result[name]=rows
    return result

def verify(text, problem):
    """Return binary reward and canonical expression family (or None). No eval."""
    matches=re.findall(r'<answer>\s*(.*?)\s*</answer>',text,re.S)
    if len(matches)!=1 or len(matches[0])>160: return 0,None
    s=matches[0].strip()
    if not re.fullmatch(r'[0-9+*/()\-\s]+',s): return 0,None
    try:
        tree=ast.parse(s,mode='eval'); used=[]
        def visit(node):
            if isinstance(node,ast.Constant) and type(node.value) is int and 1<=node.value<=12:
                used.append(node.value); return Fraction(node.value),str(node.value)
            if isinstance(node,ast.BinOp) and type(node.op) in (ast.Add,ast.Sub,ast.Mult,ast.Div):
                a,sa=visit(node.left); b,sb=visit(node.right)
                op=type(node.op); symbol={ast.Add:'+',ast.Sub:'-',ast.Mult:'*',ast.Div:'/'}[op]
                if op in (ast.Add,ast.Mult): sa,sb=sorted((sa,sb))
                val={ast.Add:lambda:a+b,ast.Sub:lambda:a-b,ast.Mult:lambda:a*b,ast.Div:lambda:a/b}[op]()
                return val,f'({sa}{symbol}{sb})'
            raise ValueError('invalid operation')
        val,family=visit(tree.body)
        if Counter(used)==Counter(problem.numbers) and val==problem.target: return 1,family
    except (SyntaxError,ValueError,ZeroDivisionError,RecursionError): pass
    return 0,None

from functools import lru_cache
from itertools import combinations
@lru_cache(maxsize=16384)
def enumerate_expr(nums):
    """Enumerate canonical expression trees using all inputs; exact for this grammar."""
    if len(nums)==1: return frozenset([(Fraction(nums[0]),str(nums[0]))])
    out=set(); n=len(nums)
    for k in range(1,n):
        for inds in combinations(range(n),k):
            left=tuple(nums[i] for i in inds); right=tuple(nums[i] for i in range(n) if i not in inds)
            for a,sa in enumerate_expr(left):
                for b,sb in enumerate_expr(right):
                    x,y=sorted((sa,sb)); out.add((a+b,f'({x}+{y})')); out.add((a*b,f'({x}*{y})')); out.add((a-b,f'({sa}-{sb})'))
                    if b: out.add((a/b,f'({sa}/{sb})'))
    return frozenset(out)

def solution_families(problem):
    return {s for v,s in enumerate_expr(tuple(sorted(problem.numbers))) if v==problem.target}
