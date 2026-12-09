"""Extract one measured out-and-back from the first week of each bus log."""
import json,os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '数据/初赛数据/原始完整报文数据_39GB'
CITIES = ['江苏无锡','浙江杭州','辽宁本溪','重庆城区']

def extract(file, car, wider=False):
    df = pd.read_csv(file,usecols=['数据时间','车速 km/h','经度','纬度'],nrows=(300000 if car==13 else 120000) if wider else 45000)
    df = df.dropna().sort_values('数据时间').drop_duplicates('数据时间')
    df = df[df['经度'].between(100,130) & df['纬度'].between(20,45)]
    gps = df[['经度','纬度']].to_numpy()
    time = pd.to_datetime(df['数据时间'].str.strip(), format='mixed').to_numpy('datetime64[s]').astype('int64')
    xy = (gps-gps[0])*[111.195*np.cos(np.deg2rad(np.median(gps[:,1]))),111.195]
    step = np.linalg.norm(np.diff(xy,axis=0),axis=1)
    length = np.r_[0,np.cumsum(step)]
    dt = np.diff(time)
    # A data interruption is allowed only for a stationary layover.
    bad = np.r_[0,np.cumsum((step>0.45)|((dt>60)&(step>.035))|(dt>1800)|(step>dt*.030+.03))]
    stopped = df['车速 km/h'].to_numpy() < 1
    transitions = np.diff(np.r_[False,stopped,False].astype(int))
    pauses = [(i,j) for i,j in zip(np.where(transitions==1)[0],np.where(transitions==-1)[0]-1) if time[j]-time[i]>=10 and np.linalg.norm(xy[i]-xy[j])<.08]
    terminals = [(i,j) for i,j in pauses if time[j]-time[i]>=(30 if wider else 50)]
    candidates = []
    for k,(_,a) in enumerate(terminals):
        for b,_ in terminals[k+2:]:
            duration=time[b]-time[a]
            if duration>14400: break
            if duration<1800 or bad[a]!=bad[b] or np.linalg.norm(xy[b]-xy[a])>.45:continue
            samples=np.arange(a,b+1,4)
            radius=np.linalg.norm(xy[samples]-xy[a],axis=1)
            if radius.max()<(1.2 if wider else 2):continue
            far=samples[np.argmax(radius)]
            turns=[(i,j) for i,j in (pauses if wider else terminals) if a<i<=j<b and np.linalg.norm(xy[i]-xy[far])<.6]
            if not turns:continue
            u,v=max(turns,key=lambda ij:np.linalg.norm(xy[ij[0]]-xy[a]))
            left,right=xy[a:u+1:6],xy[v:b+1:6]
            l1,l2=length[u]-length[a],length[b]-length[v]
            if min(len(left),len(right))<12 or min(l1,l2)<.65*max(l1,l2) or max(l1,l2)>2.8*radius.max():continue
            overlap=min((cKDTree(left).query(right)[0]<.3).mean(),(cKDTree(right).query(left)[0]<.3).mean())
            if overlap<.62:continue
            score=overlap+min(l1,l2,18)*.018-np.linalg.norm(xy[b]-xy[a])*.5
            candidates.append((score,a,u,v,b))
    # Also evaluate return pairs already identified by the competition preprocessing.
    index_path=Path(os.environ['SOC_DATA_ROOT'])/'25车留一_F18融合验证_单程拆分/cache/25车_样本索引.csv'
    table=pd.read_csv(index_path,usecols=['vehicle_id','parent_segment_id','segment_id','start_time','end_time'])
    pairs=table[(table.vehicle_id==car)&table.segment_id.str.endswith(('_A','_B'))]
    for _,pair in pairs.groupby('parent_segment_id'):
        if len(pair)!=2:continue
        pair=pair.sort_values('start_time')
        bounds=pd.to_datetime([pair.start_time.iloc[0],pair.end_time.iloc[0],pair.end_time.iloc[1]]).to_numpy('datetime64[s]').astype('int64')
        a,u,b=np.searchsorted(time,bounds)
        if b>=len(time) or not np.array_equal(time[[a,u,b]],bounds) or bad[a]!=bad[b]:continue
        if np.linalg.norm(xy[a]-xy[b])>.65:continue
        score=.85+min(length[u]-length[a],length[b]-length[u],18)*.018
        candidates.append((score,a,u,u,b))
    if not candidates and not wider:return extract(file,car,True)
    if not candidates:raise ValueError(file)
    def leg(a,b):
        marks=[a]
        for i,j in pauses:
            m=(i+j)//2
            if a<i<=j<b and length[m]-length[marks[-1]]>=.22 and length[b]-length[m]>=.22:marks.append(m)
        marks.append(b)
        # Retain all GPS samples, including their measured times.
        return dict(path=np.round(gps[a:b+1],6).tolist(),marks=[int(i-a) for i in marks],
                    seconds=(time[a:b+1]-time[a]).tolist(),start=str(pd.Timestamp(int(time[a]),unit='s')),end=str(pd.Timestamp(int(time[b]),unit='s')))
    winner=None
    for item in sorted(candidates,reverse=True)[:160]:
        score,a,u,v,b=item
        # Long closed parent segments sometimes contain repeated circuits. Isolate
        # the single excursion containing the selected turnaround.
        origin=xy[a]
        near=np.linalg.norm(xy-origin,axis=1)<.16
        departed=np.flatnonzero(near[a:u])
        arrived=np.flatnonzero(near[v:b+1])
        if len(departed):
            last=a+departed[-1]
            earlier=[j for _,j in pauses if a<=j<=last and near[j]]
            a=max(earlier,default=last)
        if len(arrived):
            first=v+arrived[0]
            later=[i for i,_ in pauses if first<=i<=b and near[i]]
            b=min(later,default=first)
        legs=[leg(a,u),leg(v,b)]
        n=min(len(side['marks']) for side in legs)
        rank=(min(n,10),score)
        if winner is None or rank>winner[0]:winner=(rank,legs)
    if winner[0][0]<5 and not wider:return extract(file,car,True)
    return winner[1]

def build():
    routes={}
    for city_index,city in enumerate(CITIES):
        for n in range(1,6):
            car=city_index*5+n
            routes[car]=extract(SOURCE/city/f'{n:02}.csv',car)
    semifinal=next((Path(os.environ['SOC_DATA_ROOT'])/'数据/复赛数据').rglob('训练数据/01.csv')).parent
    for car in range(21,26):
        file=semifinal/f'{car-20:02}.csv' if car<25 else Path(os.environ['SOC_DATA_ROOT'])/'数据/复赛验证车辆全量数据/复赛验证片段来源.csv'
        routes[car]=extract(file,car)
        print(car,[len(x['marks']) for x in routes[car]],flush=True)
    (HERE.parents[1]/'trips.js').write_text('window.recordedTrips='+json.dumps(routes,separators=(',',':')),encoding='utf8')
if __name__=='__main__':
    build()
