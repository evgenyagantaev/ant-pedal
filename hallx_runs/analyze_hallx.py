import json,glob,random,math,sys
def load(v):
    out=[]
    for f in sorted(glob.glob(f'r_{v}_*.json')):
        s=open(f).read().strip()
        if s: out+=json.loads(s)
    return sorted(out,key=lambda r:r['seed'])
def ci(x):
    n=len(x);m=sum(x)/n;sd=math.sqrt(sum((a-m)**2 for a in x)/(n-1)) if n>1 else 0
    return m,1.96*sd/math.sqrt(n)
def med(x): y=sorted(x);return y[len(y)//2]
def perm(a,b,R=20000):  # парный знаковый перестановочный тест по сидам
    d=[x-y for x,y in zip(a,b)];obs=abs(sum(d));random.seed(1);c=0
    for _ in range(R):
        if abs(sum(x if random.random()<.5 else -x for x in d))>=obs-1e-12:c+=1
    return (c+1)/(R+1)
names={'v1':'v1 (логи, переключатель выкл.)','hallX':'**точный репорт через зал**','hallXb':'зал, реплика (τ 20/90 вместо 30/120)','noise':'зал + шум места 20%','mem':'зал + короткая память 50 тиков','coarse':'зал + грубое время 25 тиков'}
vs=[v for v in names if load(v)]
base=load('v1')
print('| вариант | сидов | обнаружение, медиана | верное до, % | верное после, % | еда/тик до | еда/тик после | голодных до / после | ложное убеждение, % | ложная педаль в контроле, % | вылазок разведчиков |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for v in vs:
    R=load(v);f=lambda k,s=1:'%.1f ± %.1f'%tuple(s*x for x in ci([r[k] for r in R]))
    g=lambda k:'%.2f ± %.2f'%ci([r[k] for r in R])
    print(f"| {names[v]} | {len(R)} | {med([r['disc'] for r in R])} | {f('bel',100)} | {f('bel2',100)} | {g('food')} | {g('food2')} | {sum(r['food']<0.7 for r in R)} / {sum(r['food2']<0.7 for r in R)} | {f('wrong',100)} | {f('ctrl',100)} | {round(sum(r['mis'] for r in R)/len(R))} |")
print()
for v in vs:
    if v=='v1':continue
    R=load(v);S={r['seed']:r for r in R};B=[b for b in base if b['seed'] in S];R=[S[b['seed']] for b in B]
    ps=[]
    for k,lab,sc in [('bel','верное до',100),('bel2','верное после',100),('food','еда до',1),('food2','еда после',1),('ctrl','ложная в контроле',100)]:
        a=[r[k] for r in R];b=[r[k] for r in B]
        ps.append(f"{lab} {sc*sum(a)/len(a):.{1 if sc==100 else 2}f} против {sc*sum(b)/len(b):.{1 if sc==100 else 2}f} (p={perm(a,b):.3g})")
    print(f"- {names[v]} против v1 ({len(R)} общих сидов): "+'; '.join(ps))
