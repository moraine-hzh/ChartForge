"""Re-cut only the existing Sound swipe and tap recordings. No new synthesis."""
from pathlib import Path
import sys, base64, json
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly

ROOT=Path(__file__).resolve().parents[1]
kit=ROOT/'website'/'kit.js'
src=kit.read_text(encoding='utf-8')
head, original=src.split('kitPCM=')
bank=json.loads(original)
def cut(path,start,rate,low,high):
    x,sr=sf.read(path)
    x=x.mean(axis=1)[round(start*sr):round((start+.15)*sr)]
    x=sosfilt(butter(2,[low,high],fs=sr,btype='bandpass',output='sos'),x)
    y=resample_poly(x,200,round(sr/160*rate))
    return y/abs(y).max()
def pcm(name):
    return np.frombuffer(base64.b64decode(bank[name]),'<i2')/32768
def metrics(name,y):
    print(name,'length',round(len(y)/32,1),'ms','peak ms',round(abs(y).argmax()/32,2),
          'initial 10ms rms',round(np.mean(y[:320]**2)**.5,3),
          'late rms',round(np.mean(y[1280:]**2)**.5,3),'peak',round(max(abs(y)),3))
before=pcm('slide')
swipe=cut(sys.argv[1],.140,1.48,490,10500)
snap=cut(sys.argv[2],.1748,1.12,280,12200)
body=cut(sys.argv[2],.0879,.75,165,3000)
t=np.arange(2496)/32
# Stack the dry attack with the brush. The very short high end distinguishes
# the direction change from the longer ringing pink notes.
y=(swipe[:len(t)]*.82*np.exp(-t/28)+snap[:len(t)]*.91*np.exp(-t/17)+body[:len(t)]*.51)
y=np.tanh(y*1.38)
y*=.88/np.max(abs(y))
y[:8]*=np.linspace(0,1,8)
y[-380:]*=np.linspace(1,0,380)
bank['slide']=base64.b64encode(np.rint(y*32767).astype('<i2')).decode()
metrics('old',before);metrics('edited',y)
kit.write_text(head+'kitPCM='+json.dumps(bank,separators=(',',':'))+'\n',encoding='utf8',newline='\n')
pause=np.zeros(3900)
check=np.concatenate([x for a in [before,pcm('slide'),pcm('tap'),pcm('flick'),pcm('slide'),pcm('slide')] for x in [a,pause]])
sf.write(ROOT/'.work/swipe-check.wav',check*.7,32000)
