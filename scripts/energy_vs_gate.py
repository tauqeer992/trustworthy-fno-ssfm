"""Energy vs ensemble gate at matched coverage, per regime. Needs results/per_case.csv (extra_metrics.py)."""
import csv, json
from collections import defaultdict
rows=list(csv.DictReader(open('results/per_case.csv')))
for r in rows:
    for k in ['nmse','unc','energy_rel_err']: r[k]=float(r[k])
    r['accept']=r['accept']=='True'
def regime(name,pred):
    sub=[r for r in rows if pred(r['set'])]
    if not sub: return
    cov=sum(r['accept'] for r in sub)/len(sub)
    gate_fa=[r for r in sub if r['accept'] and r['nmse']>1e-2]
    out={'regime':name,'n':len(sub),'gate_coverage':cov,
         'gate_fa_of_accepted':len(gate_fa)/max(1,sum(r['accept'] for r in sub))}
    for score in ['energy_rel_err','unc']:
        s=sorted(sub,key=lambda r:r[score]); k=int(round(cov*len(s))); acc=s[:k]
        out[score+'_fa_of_accepted']=sum(r['nmse']>1e-2 for r in acc)/max(1,k)
    # combined rank score (exploratory, post-hoc)
    for score in ['energy_rel_err','unc']:
        s=sorted(sub,key=lambda r:r[score])
        for i,r in enumerate(s): r.setdefault('rank',0); r['rank']+=i/len(s)
    s=sorted(sub,key=lambda r:r['rank']); k=int(round(cov*len(s))); acc=s[:k]
    out['combined_rank_fa_of_accepted']=sum(r['nmse']>1e-2 for r in acc)/max(1,k)
    for r in sub: r.pop('rank',None)
    print(json.dumps(out,indent=1)); return out
res=[]
res.append(regime('joint',lambda s:s=='joint'))
res.append(regime('pooled_shift_f_le_0.25',lambda s:s.startswith('shift_') and float(s.split('_f')[1])<=0.25))
res.append(regime('shift_width_f_le_0.25',lambda s:s.startswith('shift_width') and float(s.split('_f')[1])<=0.25))
res.append(regime('shift_width_all',lambda s:s.startswith('shift_width')))
res.append(regime('shape_supergauss',lambda s:s=='shape_supergauss'))
res.append(regime('id_shape_noise',lambda s:s in('test_id','shape_double','shape_supergauss','noise_0.01','noise_0.05')))
json.dump(res,open('results/energy_vs_gate.json','w'),indent=1)
print('wrote results/energy_vs_gate.json')
