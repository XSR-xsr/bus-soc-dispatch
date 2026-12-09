"""Inference contexts from the recorded bus trip's departure telemetry."""
import json,os
from pathlib import Path
import numpy as np
import pandas as pd
import torch

def station_rows(car, module, net, mean, std):
    here=Path(__file__).resolve().parent
    legs=json.loads((here.parents[1]/'trips.js').read_text(encoding='utf-8-sig').split('=',1)[1])[str(car)]
    folder=Path(os.environ['SOC_DATA_ROOT'])/'数据'
    if car<=20:
        city=['江苏无锡','浙江杭州','辽宁本溪','重庆城区'][(car-1)//5]
        source=folder/'初赛数据/原始完整报文数据_39GB'/city/f'{(car-1)%5+1:02}.csv'
    elif car<25:
        source=next((folder/'复赛数据').rglob(f'训练数据/{car-20:02}.csv'))
    else:
        source=folder/'复赛验证车辆全量数据/复赛验证片段来源.csv'
    signals=['SOC','车速 km/h','总电压 V','总电流 A','驱动电机转速 r/min','驱动电机温度','驱动电机控制器温度','电机控制器直流母线电流 A','电池单体电压最高值','电池单体电压最低值','最低温度值']
    chunks=[]
    for block in pd.read_csv(source,usecols=signals+['数据时间','累计里程 km'],chunksize=12000):
        block.index=pd.to_datetime(block.pop('数据时间').str.strip(),format='mixed')
        chunks.append(block)
        if block.index.max()>=pd.Timestamp(legs[-1]['end']):break
    raw=pd.concat(chunks).sort_index()
    raw=raw[~raw.index.duplicated()]
    rows=[{},{}]
    for direction,leg in enumerate(legs):
        for i,j in zip(leg['marks'],leg['marks'][1:]):
            stamp=pd.Timestamp(leg['start'])+pd.Timedelta(seconds=leg['seconds'][i])
            window=raw.loc[:stamp].tail(91)
            seq=window[signals].to_numpy(np.float32)
            if len(seq)!=91 or not np.isfinite(seq).all():continue
            a,b=leg['path'][i],leg['path'][j]
            distance=np.hypot((a[0]-b[0])*np.cos(np.radians(a[1])),a[1]-b[1])*111.195

            rem=leg['seconds'][j]-leg['seconds'][i]
            features=[seq[-1,0],rem,*a,*b]
            for channel in seq[:,7:].T:features.extend([channel.mean(),channel[-1],channel.std()])
            mile=window['累计里程 km'].iloc[-1]-window['累计里程 km'].iloc[0]
            static=module.slim_static(np.array([[rem,mile,seq[-1,0],seq[:,3].mean(),seq[:,3].std()]]))[0]
            x=module.slim_sequence(seq[None])[0]
            with torch.no_grad():
                h=net.gru(torch.tensor(np.clip((x-mean)/std,-5,5)).reshape(1,1,-1))[0].flatten()
                base=net.head[0].weight[:,:48]@h+net.head[0].bias
            rows[direction][str(i)]=[np.asarray(features,float).tolist(),static.tolist(),base.tolist(),distance]
    return rows

