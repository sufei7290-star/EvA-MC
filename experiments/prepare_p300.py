"""python prepare_p300.py --root /path/to/extracted_archive --out ./P300_EvAMC
Requires numpy, scipy, openpyxl. Produces clean event epochs, labels, audit and shared test masks.
"""
import argparse,csv,json,re,zipfile,posixpath
from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET
import numpy as np
from scipy.signal import butter,sosfiltfilt
import openpyxl
FS=250; T=200; C=20
CH='Fz F3 F4 Cz C3 C4 T7 T8 CP3 CP4 CP5 CP6 Pz P3 P4 P7 P8 Oz O1 O2'.split()
ALPHABET='ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890'
TEST=dict(zip(range(13,18),'MF52I')); VAL={4,10}
RATIOS=[.1,.3,.5,.7]; SEEDS=list(range(2026,2031))
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def paths(z):
    book=ET.fromstring(z.read('xl/workbook.xml')); rel=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
    targets={x.attrib['Id']:x.attrib['Target'] for x in rel}
    out={}
    for s in book.findall('m:sheets/m:sheet',NS):
        t=targets[s.attrib['{'+NS['r']+'}id']];out[s.attrib['name']]=t.lstrip('/') if t.startswith('/') else posixpath.normpath(posixpath.join('xl',t))
    return out

def signal(z,p):
    # Original Excel sheets are numeric and headerless; check contiguous cells.
    root=ET.fromstring(z.read(p));rows=root.findall('m:sheetData/m:row',NS); vals=[]
    for i,row in enumerate(rows,1):
        cells=row.findall('m:c',NS); assert int(row.attrib['r'])==i and len(cells)==C,(p,i)
        for j,cell in enumerate(cells):
            assert cell.attrib['r']==f'{chr(65+j)}{i}',(p,i,j)
            vals.append(float(cell.find('m:v',NS).text))
    x=np.asarray(vals).reshape(-1,C);assert np.isfinite(x).all();return x

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    sos=butter(4,[.5,20],btype='bandpass',fs=FS,output='sos');X={s:[] for s in ['train','val','test']};Y={s:[] for s in X};meta=[];trials=[]
    for n in range(1,6):
        sid=f'S{n}'
        for source in ['train','test']:
            ef=list(a.root.rglob(f'{sid}_{source}_event.xlsx'));df=list(a.root.rglob(f'{sid}_{source}_data.xlsx'));assert len(ef)==len(df)==1
            w=openpyxl.load_workbook(ef[0],read_only=True,data_only=True)
            with zipfile.ZipFile(df[0]) as z:
                sp=paths(z)
                for es in w.worksheets:
                    char=int(re.match(r'char(\d+)',es.title)[1])
                    if source=='test' and char not in TEST:continue
                    e=np.asarray(list(es.values),dtype=np.int64);assert e.shape==(66,2),(sid,es.title,e.shape)
                    if source=='train':
                        tid=int(e[0,0])-101;assert 0<=tid<36;target=ALPHABET[tid];assert '('+target+')' in es.title
                        split='val' if char in VAL else 'train'
                    else:
                        assert e[0,0]==666;target=TEST[char];tid=ALPHABET.index(target);split='test'
                    target_codes={tid//6+1,tid%6+7}
                    for ri in range(5):
                        block=e[1+ri*13:1+(ri+1)*13];assert set(block[:12,0])==set(range(1,13)) and block[12,0]==100,(sid,es.title,ri)
                    assert np.all(np.diff(e[:,1])>=0)
                    raw=signal(z,sp[es.title]);filt=sosfiltfilt(sos,raw,axis=0);before=len(X[split]);pos=0
                    for code,sample in e[1:]:
                        if code==100:continue
                        start=int(sample)-1;end=start+T;assert start>=0 and end<=len(raw),(sid,es.title,sample,len(raw))
                        label=int(code in target_codes);pos+=label
                        meta.append(dict(split=split,index=len(X[split]),subject=sid,character_id=char,target=target,flash_code=int(code),event_sample_1based=int(sample),start_0based=start,end_exclusive=end,label=label,trial_id=f'{sid}_char{char:02d}'))
                        X[split].append(filt[start:end].astype(np.float32));Y[split].append(label)
                    assert len(X[split])-before==60 and pos==10
                    trials.append(dict(subject=sid,character_id=char,target=target,split=split,raw_samples=len(raw),events=60,positive=10))
            w.close();print(sid,source,{k:len(v) for k,v in X.items()},flush=True)
    for s in X:X[s]=np.stack(X[s]);Y[s]=np.asarray(Y[s],np.int64)
    assert [len(Y[s]) for s in X]==[3000,600,1500]
    mu=X['train'].mean(axis=(0,1),dtype=np.float64);std=X['train'].std(axis=(0,1),dtype=np.float64);assert (std>1e-8).all()
    for s in X:X[s]=((X[s]-mu.astype(np.float32))/std.astype(np.float32)).astype(np.float32);assert np.isfinite(X[s]).all()
    groups={s:{r['trial_id'] for r in meta if r['split']==s} for s in X};assert not(groups['train']&groups['val'] or groups['train']&groups['test'] or groups['val']&groups['test'])
    masks=np.ones((5,4,len(Y['test']),C),np.uint8)
    for i,seed in enumerate(SEEDS):
        for j,r in enumerate(RATIOS):
            rng=np.random.default_rng(seed);k=int(C*r+.5);ids=np.argsort(rng.random((len(Y['test']),C)),axis=1)[:,:k];np.put_along_axis(masks[i,j],ids,0,axis=1);assert (masks[i,j].sum(1)==C-k).all()
    np.savez_compressed(a.out/'P300_event_dataset.npz',**{f'X_{s}':X[s] for s in X},**{f'y_{s}':Y[s] for s in Y},channel_mean=mu,channel_std=std,channels=np.array(CH),mask_test=masks,mask_seeds=np.array(SEEDS),missing_ratios=np.array(RATIOS))
    for fname,rows in [('event_metadata.csv',meta),('trial_audit.csv',trials)]:
        with (a.out/fname).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    audit={'source':'2020 NPMCM C attachment 1','fs_hz':FS,'epoch':'0-800 ms, 200 points; sample indices interpreted as 1-based','filter':'4th-order Butterworth 0.5-20 Hz, zero-phase per recording','normalization':'per channel, training epochs only','validation_chars':sorted(VAL),'known_test_chars':TEST,'subject_overlap':True,'trial_overlap':False,'split':{s:{'X_shape':list(X[s].shape),'y_shape':list(Y[s].shape),'class_counts':{str(k):int(v) for k,v in Counter(Y[s]).items()},'trials':len(groups[s])} for s in X},'mask_test_shape':list(masks.shape),'mask_axes':['mask_seed','missing_ratio','sample','channel'],'mask_semantics':'1 observed; 0 missing','mask_counts':[2,6,10,14],'notes':'NumPy masks, not claimed identical to legacy TeCh RNG. Excludes unknown char18-22. Target labels are stimulus labels, not directly observed P300 responses.'}
    (a.out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
