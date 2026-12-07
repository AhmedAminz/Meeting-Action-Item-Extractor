import re, json, glob, os, sys
import xml.etree.ElementTree as ET
from pathlib import Path
raw=Path(sys.argv[1]); out=Path(sys.argv[2])
NID='{http://nite.sourceforge.net/}id'
(out/'transcripts').mkdir(parents=True,exist_ok=True); (out/'candidates').mkdir(exist_ok=True)
types={e.get(NID):(e.get('name'),e.get('gloss')) for e in ET.parse(raw/'ontologies/da-types.xml').iter() if e.get(NID)}
meta={m.get('observation'):m for m in ET.parse(raw/'corpusResources/meetings.xml').getroot().iter('meeting')}
index=[]; skipped=[]
for mid,m in sorted(meta.items()):
    spk={s.get('nxt_agent'):(s.get('global_name'),s.get('role')) for s in m.findall('speaker')}
    utts=[]
    for ag in sorted(spk):
        wf=raw/f'words/{mid}.{ag}.words.xml'; df=raw/f'dialogueActs/{mid}.{ag}.dialog-act.xml'
        if not (wf.exists() and df.exists()): continue
        words=list(ET.parse(wf).getroot()); pos={w.get(NID):i for i,w in enumerate(words)}
        for d in ET.parse(df).getroot().findall('dact'):
            child=d.find('{http://nite.sourceforge.net/}child')
            ids=re.findall(r'id\(([^)]+)\)',child.get('href'))
            seg=words[pos[ids[0]]:pos[ids[-1]]+1]
            text=''
            for w in seg:
                if w.tag!='w' or not w.text: continue
                text+=w.text if w.get('punc') else ' '+w.text
            ptr=d.find('{http://nite.sourceforge.net/}pointer[@role="da-aspect"]')
            t=types.get(re.search(r'id\(([^)]+)\)',ptr.get('href')).group(1),('?','?')) if ptr is not None else ('?','?')
            st=next((float(w.get('starttime')) for w in seg if w.get('starttime')),0.0)
            utts.append(dict(da_id=d.get(NID),speaker=ag,participant=spk[ag][0],role=spk[ag][1],start=st,da=t[0],text=text.strip()))
    if not utts: skipped.append(mid); continue
    utts.sort(key=lambda u:(u['start'],u['speaker']))
    for i,u in enumerate(utts,1): u['utterance_id']=f'U{i:04d}'
    json.dump(dict(meeting_id=mid,date=m.get('dateOnly'),type=m.get('type'),utterances=utts),open(out/f'transcripts/{mid}.json','w'),indent=1)
    by={u['da_id']:u['utterance_id'] for u in utts}
    ab=raw/f'abstractive/{mid}.abssumm.xml'; acts={}
    if ab.exists():
        a=ET.parse(ab).getroot().find('actions')
        if a is not None:
            for s in a.findall('sentence'):
                if (s.text or '').strip()!='*NA*': acts[s.get(NID)]={'summary':s.text,'linked_utterances':[]}
    sl=raw/f'extractive/{mid}.summlink.xml'
    if sl.exists():
        for l in ET.parse(sl).getroot():
            p={c.get('role'):c.get('href') for c in l}
            sid=re.search(r'id\(([^)]+)\)',p['abstractive']).group(1)
            if sid in acts:
                for x in re.findall(r'id\(([^)]+)\)',p['extractive']):
                    if x in by: acts[sid]['linked_utterances'].append(by[x])
    json.dump(list(acts.values()),open(out/f'candidates/{mid}.json','w'),indent=1)
    index.append((mid,m.get('type'),len(utts),len(acts),sum(1 for v in acts.values() if not v['linked_utterances'])))
with open(out/'index.csv','w') as f:
    f.write('meeting_id,type,utterances,ami_action_sentences,actions_without_summlink\n')
    for r in index: f.write(','.join(map(str,r))+'\n')
print(len(index),'built;',len(skipped),'skipped (no dialogue acts)')
print('utts',sum(r[2] for r in index),'actions',sum(r[3] for r in index),'unlinked',sum(r[4] for r in index))
for r in index:
    if r[0].startswith('ES2002'): print(r)
