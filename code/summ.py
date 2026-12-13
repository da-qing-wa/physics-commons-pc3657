import sys,json
c=float(sys.argv[1]); tag=sys.argv[2] if len(sys.argv)>2 else ''
rows=[json.loads(l) for l in sys.stdin if l.startswith('{')]
ok=[r for r in rows if min(r['chanU'],r['chanSUS'])>=0.9*c]
ok.sort(key=lambda r:r['res'])
print(tag,'c=%g'%c,'n',len(rows),'feasible',len(ok),'best res',['%.3e'%r['res'] for r in ok[:5]],'res/c^2',['%.3e'%(r['res']/c**2) for r in ok[:2]])
