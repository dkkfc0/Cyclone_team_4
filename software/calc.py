"""Recalculate the mass fractions, descriptive statistics and design point."""
from pathlib import Path
from statistics import mean, stdev
import csv
root = Path(__file__).resolve().parents[1]
def write(name, rows):
    with (root/'analysis'/name).open('w', encoding='utf-8', newline='') as f:
        csv.writer(f).writerows(rows)
with (root/'data/raw/mass.csv').open(encoding='utf-8') as f:
    data = list(csv.DictReader(f))
groups = {}
rows = [['id','unaccounted_g','collected_pct','low_pct','high_pct']]
for r in data:
    a, b = float(r['before_g']), float(r['after_g'])
    assert a > 0 and 0 <= b <= a
    y = 100*b/a
    groups.setdefault(r['fraction'], []).append(y)
    # Conservative bounds assuming each recorded mass is accurate to 0.1 g.
    rows.append([r['id'],round(a-b,2),y,100*(b-.1)/(a+.1),100*(b+.1)/(a-.1)])
write('runs.csv', rows)
stats = [['fraction','n','mean_pct','sample_sd_pp','min_pct','max_pct']]
for name, v in groups.items():
    stats.append([name,len(v),mean(v),stdev(v),min(v),max(v)])
write('summary.csv',stats)
delta = mean(groups['крупная'])-mean(groups['мелкая'])
print('Difference (pp)',delta)
coarse = [r for r in data if r['fraction']=='крупная']
assert all(a['after_g']==b['before_g'] for a,b in zip(coarse,coarse[1:]))
a,b = float(coarse[0]['before_g']),float(coarse[-1]['after_g'])
write('chain.csv',[['initial_g','final_g','retained_pct','low_pct','high_pct'],
                   [a,b,100*b/a,100*(b-.1)/(a+.1),100*(b+.1)/(a-.1)]])
D, rho, v0 = .06, 1.2, 3.5
F = .785*D**2
q = F*v0
xi = 120
dp = xi*rho*v0**2/2
write('air.csv',[['mode','area_m2','flow_m3_min','mass_kg_s','v_m_s','xi','dp_Pa','air_power_W','input_power_W'],
                 ['optimal_speed',F,q*60,rho*q,v0,xi,dp,q*dp,12*.5]])
