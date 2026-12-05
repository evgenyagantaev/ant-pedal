import sys,re
L=[]
for f in sys.argv[1:]:
  for l in open(f):
    m=re.search(r'bel ([\d.]+) bel2 ([\d.]+) food ([\d.]+) starv (\d+) \| ctrl_fp ([\d.]+)',l)
    if m: b,b2,fd,st,fp=map(float,m.groups()); L.append((b+b2-2*fp-st/16,l.strip()))
for s,l in sorted(L)[::-1][:15]: print('%.2f'%s,l)
