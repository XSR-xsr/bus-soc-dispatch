from pathlib import Path
import sys,json,importlib.util
import numpy as np,pandas as pd,torch
import os
import lightgbm as lgb
import fusion as m
root=Path(os.environ['SOC_DATA_ROOT'])
cache=root/'25车留一_F18融合验证_单程拆分'/'cache'
t=pd.read_csv(cache/'25车_样本索引.csv')
z=np.load(cache/'25车_模型输入.npz')
x,s=z['X'],z['S']
y=(t.SOC_last-t.goal_soc).to_numpy(float)
def arr(a): return np.asarray(a).astype(float).round(7).tolist()
def tree(n):
    if 'leaf_value' in n:return round(n['leaf_value'],8)
    return [n['split_feature'],n['threshold'],tree(n['left_child']),tree(n['right_child'])]
out=Path(__file__).resolve().parents[2]
for ci,city in enumerate(['无锡','杭州','本溪','重庆','株洲']):
    if len(sys.argv)>1 and city!=sys.argv[1]:continue
    ids=np.where((t.vehicle_id>ci*5)&(t.vehicle_id<=ci*5+5))[0]
    ordered=t.loc[ids].sort_values('start_time').groupby('vehicle_id')
    train=np.concatenate([g.index[:int(.8*len(g))] for _,g in ordered])
    val=np.setdiff1d(ids,train)
    w=m.balanced_weights(t.vehicle_id[train])
    model=lgb.LGBMRegressor(n_estimators=300,learning_rate=.05,num_leaves=63,min_child_samples=40,colsample_bytree=.8,reg_lambda=2,random_state=42,n_jobs=4,verbosity=-1)
    f=t[m.F18].to_numpy()
    model.fit(f[train],y[train],sample_weight=w)
    # Capture the fitted network restored by the project's training function.
    nets=[]
    orig=m.GRUNet
    def make(*args):
        net=orig(*args);nets.append(net);return net
    m.GRUNet=make
    pred,_=m.fit_gru(x,s,y,train,w,x[val],s[val],y[val],m.balanced_weights(t.vehicle_id[val]),max_epochs=35)
    m.GRUNet=orig
    weight,_=m.choose_weight(y[val],model.predict(f[val]),pred,m.balanced_weights(t.vehicle_id[val]))
    net=nets[0]
    xm,xs=x[train].mean(0),x[train].std(0)+1e-6
    sm,ss=s[train].mean(0),s[train].std(0)+1e-6
    data=dict(city=city,weight=weight,trees=[tree(a['tree_structure']) for a in model.booster_.dump_model()['tree_info']],sm=arr(sm),ss=arr(ss),scale=max(abs(y[train])),cars={},W=arr(net.head[0].weight.detach().numpy()[:,48:]),v=arr(net.head[3].weight.detach().numpy()[0]),b=float(net.head[3].bias.detach()[0]))
    for car,g in t.loc[train].groupby('vehicle_id'):
        g=g[(g.rem>0)&(g['经度_当前']>0)&(g['经度_终点']>0)]
        g=g.sample(min(350,len(g)),random_state=42)
        rows=[]
        for i in g.index:
            a=f[i]
            km=((111*(a[3]-a[5]))**2+(111*np.cos(np.radians(a[3]))*(a[2]-a[4]))**2)**.5
            if not .15<km<40:continue
            with torch.no_grad():
                h=net.gru(torch.tensor(np.clip((x[i]-xm)/xs,-5,5)).reshape(1,1,-1))[0].flatten()
                base=net.head[0].weight[:,:48]@h+net.head[0].bias
            rows.append([arr(a),arr(s[i]),arr(base),round(km,4)])
        from station_context import station_rows
        data.setdefault("departures",{})[int(car)]=station_rows(int(car),m,net,xm,xs)
        data['cars'][int(car)]=sorted(rows,key=lambda r:abs(r[3]-1.2))
    (out/f'city{ci}.js').write_text('window.cityData='+json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf8')
    print(city,weight,flush=True)



