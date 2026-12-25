"""Reproduce the four-image analysis from the repository root or any directory."""
from pathlib import Path
import csv,os
os.environ['OPENBLAS_NUM_THREADS']='1'
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from scipy import ndimage as nd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
out=root/'analysis/particles'
data=root/'data/processed'
for p in (out,data,root/'report'): p.mkdir(exist_ok=True,parents=True)
def write(path,rows):
 with open(path,'w',encoding='utf-8',newline='') as f: csv.writer(f).writerows(rows)
# Manual separators and repairs on the 896 x 414 inspection grid.
# Polygons record local edits to the binary mask only. Source photos stay intact.
cuts={1:[[(380,89),(405,93),(417,100)]],
2:[[(238,208),(240,233)],[(408,263),(422,260),(464,272)]],
3:[[(495,61),(507,42)],[(262,258),(267,301)]],
4:[[(651,270),(693,273)],[(530,35),(530,65)],[(590,37),(600,27),(626,34),(655,26)],[(317,102),(353,108),(374,110)],[(498,157),(510,144),(506,131)],[(535,207),(555,207),(558,193)],[(584,280),(604,294),(631,279)],[(417,347),(452,353),(494,343)]]}
repairs={2:[[(643,191),(684,185),(666,230),(653,245),(625,230)],[(436,190),(479,191),(454,214)],[(566,316),(599,315),(601,341),(566,346)],[(318,325),(350,324),(353,372),(325,373)],[(417,370),(432,373),(445,397),(423,407)]],
4:[[(632,37),(637,31),(649,45),(636,56)]]}
def grid(b,r):
 # Find the spatial frequency of the repeating grid in the paper background.
 z=nd.gaussian_filter(b,5)-nd.gaussian_filter(b,22)
 z[((r-b)/(r+15)>.24)|(b<32)]=0
 z=z[15:778,180:1610]
 result=[]
 for axis in (1,0):
  freq=np.fft.rfftfreq(8192)
  fft=np.abs(np.fft.rfft(z,8192,axis=axis)).mean(axis=1-axis)
  k=np.where((freq>1/60)&(freq<1/35))[0]
  result.append(1/freq[k[np.argmax(fft[k])]])
 return result
rows=[]; scales=[]
font=ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans-Bold.ttf'),23)
for j in range(1,5):
 name=f'IMG_296{j}'
 source=Image.open(root/'media/photos'/f'{name}.png').convert('RGB')
 assert source.size==(1792,828)
 a=np.array(source).astype(float)
 r,g,b=a.transpose(2,0,1)
 y,x=np.mgrid[:828,:1792]
 X=(x-900)/800; Y=(y-410)/500
 terms=np.stack([X**i*Y**k for i in range(5) for k in range(5-i)],axis=-1)
 def fit(z):
  xx=terms[::10,185:1610:10].reshape(-1,15); zz=z[::10,185:1610:10].ravel()
  w=np.ones_like(zz)
  for _ in range(9):
   t=np.linalg.lstsq(xx*w[:,None],zz*w,rcond=None)[0]
   w=np.where(zz>xx@t,1,.20)
  return terms@t
 B=nd.gaussian_filter(b,3)
 R=nd.gaussian_filter(r,3)
 bg=fit(B)
 val=(B/(bg.clip(20)))*.65+.35*R/fit(R).clip(20)
 score=(R-B)/(R+15)
 mask=(score>.29)&(val<.665)|(val<.395)
 mask[:,:160]=0;mask[:,1632:]=0
 if j==1: mask[:37]=0
 mask=nd.binary_opening(mask,iterations=5)
 mask=nd.binary_fill_holes(nd.maximum_filter(mask,7))
 mask=nd.minimum_filter(mask,7)
 sx,sy=grid(b,r)
 frac=None  # infer group only after all images have been measured
 scales.append([name,frac,sx,sy])
 m=Image.fromarray(mask.astype('uint8'))
 draw=ImageDraw.Draw(m)
 for poly in repairs.get(j,[]): draw.polygon([(2*x,2*y) for x,y in poly],fill=1)
 for line in cuts[j]: draw.line([(2*x,2*y) for x,y in line],fill=0,width=4)
 if j==4:
  draw.line([(1230,91),(1268,89),(1310,94)],fill=0,width=3)
  draw.line([(1275,90),(1327,128),(1360,144)],fill=0,width=3)
 if j==1:
  draw.polygon([(764,30),(1094,30),(1094,131),(926,70),(872,59),(800,93),(764,103)],fill=0)
 # Outline grains along visible boundaries in the dense patch. Coordinates
 # refer to the unscaled crop starting at (704,338); interstitial debris is kept separately.
 # Remove grid shadows at the dark frame edges and between adjacent grains.
 draw.rectangle((1490,0,1640,120),fill=0)
 if j==1:
  draw.rectangle((1390,45,1450,106),fill=0)
  draw.rectangle((300,195,345,249),fill=0)
 if j==2:
  draw.polygon([(1248,463),(1266,424),(1285,367),(1306,337),(1330,326),(1352,333),(1370,355),(1360,403),(1337,450),(1320,479),(1300,487)],fill=1)
  draw.rectangle((830,776,844,802),fill=1)
 if j==3:
  draw.rectangle((516,524,538,606),fill=0)
 if j==4:
  draw.rectangle((176,470,246,552),fill=0)
  draw.rectangle((1195,45,1455,132),fill=0)
  draw.polygon([(1243,136),(1256,128),(1258,100),(1270,92),(1294,99),(1320,111),(1347,136),(1367,148),(1369,171),(1344,164)],fill=1)
  draw.polygon([(1251,76),(1256,63),(1272,60),(1289,66),(1294,80),(1284,88),(1265,88)],fill=1)
  draw.rectangle((1066,386,1175,417),fill=0)
  draw.polygon([(1077,396),(1083,388),(1101,383),(1115,391),(1108,408),(1090,418),(1080,411)],fill=1)
  draw.polygon([(1107,420),(1115,401),(1127,398),(1137,405),(1156,426),(1158,440),(1110,440)],fill=1)
  draw.line([(1119,390),(1107,407),(1104,420)],fill=0,width=3)
  draw.polygon([(1235,584),(1244,590),(1249,608),(1243,619),(1229,624),(1218,613),(1217,592)],fill=1)
  draw.line([(1207,586),(1232,589),(1247,584)],fill=0,width=3)
 excluded=np.zeros_like(mask)
 if j==4:
  zone=Image.new('1',source.size)
  def offset(poly): return [(p+704,q+338) for p,q in poly]
  ImageDraw.Draw(zone).polygon(offset([(223,90),(352,92),(354,198),(445,205),(445,368),(370,366),(366,489),(103,489),(121,355),(112,276),(194,224)]),1)
  region=np.array(zone)
  grains=[
  [(121,308),(126,278),(145,258),(144,244),(159,238),(196,240),(215,248),(229,267),(243,286),(252,312),(256,330),(237,347),(216,356),(174,361),(146,351),(126,333)],
  [(286,351),(295,318),(310,310),(332,311),(348,319),(355,350),(347,368),(331,383),(308,381),(292,369)],
  [(368,230),(379,211),(396,213),(405,227),(417,239),(416,260),(406,273),(387,275),(372,263)],
  [(365,293),(375,272),(392,277),(409,284),(415,303),(404,312),(381,318)],
  [(414,336),(437,341),(441,354),(434,367),(418,365)],
  [(139,423),(145,397),(163,378),(183,376),(201,392),(196,427),(185,448),(157,451),(136,440)],
  [(194,382),(205,365),(227,354),(234,370),(235,391),(245,411),(236,427),(215,429),(199,417)],
  [(273,197),(279,175),(302,168),(320,174),(327,196),(319,215),(302,226),(283,219)],
  [(243,277),(261,253),(287,251),(306,245),(326,255),(329,273),(317,280),(282,283),(266,295),(251,291)],
  [(227,135),(234,118),(248,106),(259,108),(256,138),(239,136)],
  [(219,162),(228,143),(239,136),(259,142),(276,162),(270,189),(256,210),(231,199),(230,181)]]
  # Use an independent label for each traced grain, even where edges meet.
  traced=Image.new('L',source.size)
  for t,poly in enumerate(grains,1): ImageDraw.Draw(traced).polygon(offset(poly),t)
  tr=np.array(traced)
  region |= tr>0
  remainder=region & (score>.255) & (val<.81) & (tr==0)
  excluded |= nd.binary_opening(remainder,iterations=2)
  m.paste(0,mask=Image.fromarray(region))
 l,n=nd.label(nd.binary_fill_holes(np.array(m)))
 if j==4: l[tr>0]=n+tr[tr>0].astype(int)
 labels=np.zeros(l.shape,dtype='uint16')
 k=0
 for u,rc in enumerate(nd.find_objects(l),1):
  obj=l[rc]==u
  pixels=obj.sum()
  if pixels<500:continue
  cy,cx=nd.center_of_mass(obj)
  cx+=rc[1].start;cy+=rc[0].start
  if j==1 and cy<74:continue
  if cy>765 and cx<375 and j!=4:continue
  if rc[0].start<=(38 if j==1 else 2) or rc[0].stop>=825 or rc[1].start<=161 or rc[1].stop>=1631 or (j==4 and cx<375 and cy>700):
   excluded[rc][obj]=True
   continue
  k+=1
  labels[rc][obj]=k
  area=pixels/(sx*sy)
  rows.append([name,frac,k,round(cx,1),round(cy,1),pixels,area,2*np.sqrt(area/np.pi)])
 Image.fromarray(labels).save(out/f'{name}_labels.png')
 edges=nd.maximum_filter(labels,5)!=nd.minimum_filter(labels,5)
 preview=source.copy()
 Image.fromarray(excluded).save(out/f'{name}_excluded.png')
 orange=nd.maximum_filter(excluded,5)!=nd.minimum_filter(excluded,5)
 preview.paste((255,154,10),mask=Image.fromarray(orange))
 preview.paste((50,255,140),mask=Image.fromarray(edges))
 d=ImageDraw.Draw(preview)
 for row in rows:
  if row[0]==name:d.text((row[3],row[4]),str(row[2]),anchor='mm',font=font,fill='white',stroke_width=2,stroke_fill='black')
 preview.save(out/f'{name}_contours.jpg',quality=95)
 print(name,k)
# The identities of the samples are unknown. Rank frames by median, not by experiment ID.
ordered=sorted([s[0] for s in scales],key=lambda name:np.median([r[-1] for r in rows if r[0]==name]))
for record in rows+scales:
 record[1]='fine' if record[0] in ordered[:2] else 'coarse'
write(data/'particles.csv',[['photo','inferred_group','id','x_px','y_px','area_px','area_mm2','diameter_mm']]+rows)
write(out/'scale.csv',[['photo','inferred_group','px_per_mm_x','px_per_mm_y']]+scales)
stats=[['sample','n','min_mm','median_mm','mean_mm','max_mm','q25_mm','q75_mm']]
def diam(key):
 return np.array([r[-1] for r in rows if key in r[:2]])
for key in [s[0] for s in scales]+['coarse','fine']:
 v=diam(key)
 stats.append([key,len(v),min(v),np.median(v),np.mean(v),max(v),*np.percentile(v,[25,75])])
 print(key,len(v),np.round(stats[-1][2:],3))
write(out/'summary.csv',stats)
bins=np.arange(0,np.ceil(max(r[-1] for r in rows)*2)/2+.501,.5)
centres=(bins[1:]+bins[:-1])/2
fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
hist=[['left_mm','right_mm','coarse_n','fine_n','coarse_percent','fine_percent']]
counts=[]
for key,title,dx,color in [('coarse','Крупнее',-.103,'#86442c'),('fine','Мельче',.103,'#087780')]:
 v=diam(key);h=np.histogram(v,bins)[0];counts.append(h)
 ax.bar(centres+dx,100*h/len(v),width=.197,color=color,label=f'{title} (n = {len(v)})')
a,b=counts
for i in range(len(a)):hist.append([bins[i],bins[i+1],a[i],b[i],100*a[i]/sum(a),100*b[i]/sum(b)])
write(out/'histogram.csv',hist)
ax.set_xticks(bins,[f'{x:g}'.replace('.',',') for x in bins])
ax.set_xlim(0,bins[-1]);ax.set_ylabel('Доля частиц по числу, %');ax.set_xlabel('Эквивалентный диаметр, мм')
ax.set_axisbelow(True);ax.grid(axis='y',color='#d5dfe6');ax.spines[['top','right']].set_visible(False)
ax.legend(frameon=False,loc='upper right')
fig.savefig(root/'report/histogram.pdf')
fig.savefig(out/'histogram.png',dpi=180)

# Export group-specific tables and a single figure for the repository.
from shutil import copyfile
analysis=root/'analysis'
header=['photo','inferred_group','id','x_px','y_px','area_px','area_mm2','diameter_mm']
for group in ('coarse','fine'):
 write(data/f'{group}_sizes.csv',[header]+[r for r in rows if r[1]==group])
copyfile(out/'histogram.png',analysis/'histogram.png')
plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(20,10.6))
fig.subplots_adjust(left=.012,right=.988,top=.946,bottom=.064,hspace=.17,wspace=.02)
for ax,name in zip(axes.flat,ordered[::-1]):
 group='Крупнее' if name in ordered[2:] else 'Мельче'
 v=diam(name)
 ax.imshow(Image.open(out/f'{name}_contours.jpg'))
 ax.set_title(f'{group}   /   {name}     •     n = {len(v)}     •     медиана {np.median(v):.2f} мм'.replace('.',','),fontsize=17)
 ax.axis('off')
fig.text(.5,.026,'Зелёный контур и номер — измеренная частица. Оранжевый контур — исключённый участок.',ha='center',fontsize=16)
fig.savefig(analysis/'contours.png',dpi=180)
plt.close(fig)
