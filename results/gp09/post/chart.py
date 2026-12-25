from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from apex.review09 import read
out=Path('results/gp09/post')
a=read(out/'training.csv')
v=read(out/'validation.csv')
im=Image.new('RGB',(1440,1080),'white')
d=ImageDraw.Draw(im)
ink='#142c40'
gray='#4a6276'
teal='#007569'
orange='#b84416'
blue='#285ac5'
def txt(x,y,s,size=18,c=ink,b=False,anchor='lm'):
 d.text((x,y),s,font=ImageFont.truetype('arialbd.ttf' if b else 'arial.ttf',size),fill=c,anchor=anchor)
txt(48,50,'PPO-09   /   What changed over 100 million steps',37,b=True)
txt(48,95,'Dry conditions    /    Seed 42    /    8 training circuits, 4 validation circuits    /    Step 0 uses IL-09',21,gray)
def chart(x,y,title,rows,key,lo,hi,color):
 txt(x,y,title,23,b=True)
 x+=50
 y+=44
 for t in range(5):
  h=y+42*t
  txt(x-10,h,f'{hi-(hi-lo)*t/4:g}',16,gray,anchor='rm')
  d.line((x,h,x+560,h),'#d9e2e8',1)
 for t in range(5):txt(x+140*t,y+192,str(t*25)+'M',16,gray,anchor='mm')
 points=[(x+5.6*(float(r['step'])/1e6 if 'step' in r else float(r['million'])),y+168*(hi-float(r[key]))/(hi-lo)) for r in rows]
 if key=='legal':
  for u,w in points:d.line((u,y+168,u,w),color,11)
 else:d.line(points,color,3)
 for u,w in points:d.ellipse((u-4,w-4,u+4,w+4),color)
chart(48,154,'Training   /   Mean episode return per 5M steps',a,'mean_return',0,4,teal)
chart(752,154,'Validation   /   Legal laps out of four',v,'legal',0,4,orange)
chart(48,440,'Silverstone   /   Legal lap time (s)',v,'silverstone_s',132,140,blue)
chart(752,440,'Validation   /   Rapid reversals per second at 160+ km/h',v,'reversals',0,4,orange)
txt(48,731,'Silverstone straight   /   Applied front-wheel angle (degrees)',24,b=True)
for j,(folder,kind,tag,color) in enumerate([(out.parent/'mpc08','mpc08','MPC-08',ink),(out/'il','il09','IL-09',teal),(out/'final','ppo09','PPO-09 final',orange)]):
 f=np.load(folder/f'traces/{kind}-silverstone.npz')['frames']
 q=f[(f[:,7]>=1300)&(f[:,7]<=1700)]
 txt(910+147*j,731,tag,19,color,True)
 pts=[(98+(r[7]-1300)*3.17,879-91*np.degrees(r[5])) for r in q]
 if j==0:
  for i in [-1,0,1]:
   txt(83,879-i*91,str(i),17,gray,anchor='rm')
   d.line((98,879-i*91,1366,879-i*91),'#c3d2db',1)
  for i in range(5):txt(98+i*317,998,f'{1300+i*100} m',17,gray,anchor='mm')
 d.line(pts,color,3)
txt(48,1049,'Unfiltered steering sampled every 40 ms. Validation points use the saved checkpoints. Training rewards include changing penalties.',18,gray)
im.save(out/'telemetry.png')
im.resize((720,540)).save('.runtime/preview-post.png')
