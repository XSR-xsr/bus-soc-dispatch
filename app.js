const $=id=>document.getElementById(id);
const number=id=>Number($(id).value);
const km=(x,y,a,b)=>111.195*Math.hypot((x-a)*Math.cos((y+b)*Math.PI/360),y-b);
const clip=(n,a,b)=>Math.min(b,Math.max(a,n));
function findSimilar(ox,oy,lon,lat,soc,distance){
 const cos2=Math.cos(oy*Math.PI/180)**2;
 let best=null, bestScore=Infinity;
 for(const row of data.cars[$('car').value]){
   const f=row[0],start=km(ox,oy,f[2],f[3]),end=km(lon,lat,f[4],f[5]);
   const aligned=(lon-ox)*(f[4]-f[2])*cos2+(lat-oy)*(f[5]-f[3])>0;
   if(!aligned||start>=3||end>=3||distance>3*row[3]||distance<.01)continue;
   const score=start+end+.055*Math.abs(f[0]-soc)+.4*Math.abs(distance-row[3]);
   if(score<bestScore){best=row;bestScore=score;}
 }
 return best;
}
function estimate([ox,oy],[lon,lat],soc,interval){
 const distance=km(ox,oy,lon,lat);
 const departure=interval && data.departures?.[$('car').value]?.[direction]?.[interval.origin];
 const row=departure||findSimilar(ox,oy,lon,lat,soc,distance);
 if(!row)return null;
 const [features,stat,base,length]=row,f=features.slice(),s=stat.slice();
 f[0]=soc;f[1]=interval?.seconds??Math.max(10,f[1]*distance/length);f.splice(2,4,ox,oy,lon,lat);
 s[0]=clip(f[1]/7200,0,3);s[2]=soc/100;
 const normalized=s.map((v,i)=>clip((v-data.sm[i])/data.ss[i],-5,5));
 let neural=data.b;
 base.forEach((v,i)=>{data.W[i].forEach((weight,j)=>v+=weight*normalized[j]);neural+=Math.max(0,v)*data.v[i];});
 let trees=0;
 for(let node of data.trees){while(Array.isArray(node))node=f[node[0]]<=node[1]?node[2]:node[3];trees+=node;}
 const drop=data.weight*trees+(1-data.weight)*neural*data.scale;
 return {arrival:clip(soc-drop,0,100),distance:interval?.distance??distance,seconds:f[1]};
}
function predict(){
 if(!data||!$('form').reportValidity())return;
 let arrival=number('soc'),distance=0,seconds=0;
 const limit=number('reserve'),start=number('from'),end=number('to');
 for(let i=start;i<end;i++){
   const a=indices[i],b=indices[i+1];
   const interval=a>=0&&b>a?{origin:a,seconds:trip.seconds[b]-trip.seconds[a],distance:trackKm[b]-trackKm[a]}:null;
   const leg=estimate(stops[i],stops[i+1],arrival,interval);
   if(!leg){$('outputs').textContent='站点 '+(i+1)+' 至站点 '+(i+2)+' 未匹配到可用的出站遥测或同向历史片段。请核对行驶方向及站点位置，或在站点设置中选择“使用实测站序”。';return;}
   arrival=leg.arrival;distance+=leg.distance;seconds+=leg.seconds;
   if(arrival<=0&&i+1<end){$('outputs').textContent='预计到站点 '+(i+2)+' 前电量将耗尽，请提前调度充电。';return;}
 }
 const advice=arrival<=0?'预计途中电量耗尽，请在发车前安排补能。':arrival<=limit?'建议安排充电。确认目标站补能条件，或调度至可达充电站。':'可继续驶往目标站，到站后按实测 SOC 复核。';
 const tone=arrival<=limit?' warn':'';
 $('outputs').innerHTML=`<div class="tripline">${cities[$('city').selectedIndex]} · 车辆 ${$('car').value.padStart(2,'0')} · ${direction?'返程':'去程'}<span>站点 ${start+1} → ${end+1}</span></div>
 <div class="metrics"><div class="energy${tone}"><small>预计到站 SOC</small><strong>${arrival.toFixed(1)}<em>%</em></strong><meter min="0" max="100" value="${arrival}" aria-label="预计到站电量"></meter></div>
 <div><small>区间距离</small><strong>${distance.toFixed(2)}<em>km</em></strong></div>
 <div><small>参考用时</small><strong>${Math.ceil(seconds/60)}<em>分钟</em></strong></div></div>
 <div class="advice${tone}"><b>调度建议</b><span>${advice}</span></div>`;
}
async function load(){
 const token=++version,idx=$('city').selectedIndex;data=null;$('car').replaceChildren();$('outputs').textContent='正在加载城市模型…';
 const tag=document.createElement('script');tag.src='city'+idx+'.js';
 tag.onload=()=>{if(token!==version)return;data=window.cityData;Object.keys(data.cars).forEach(k=>$('car').add(new Option('车辆 '+k.padStart(2,'0')+(idx===4?' · 复赛 '+String(+k-20).padStart(2,'0'):''),k)));$('mapCity').textContent=cities[idx]+' / 线路示意';vehicle();};
 tag.onerror=()=>{if(token===version)$('outputs').textContent='城市模型加载失败，请刷新后重试。';};document.head.append(tag);
}
$('city').onchange=load;$('car').onchange=vehicle;$('form').onsubmit=e=>{e.preventDefault();predict();};

let data, version=0, direction=0, stops=[];
const cities=['无锡','杭州','本溪','重庆','株洲'];
const map=L.map('map',{scrollWheelZoom:false});
const tiles=L.tileLayer('https://webrd{s}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}',{
 subdomains:['01','02','03','04'],maxZoom:18,attribution:'© <a href="https://www.amap.com/" target="_blank" rel="noopener">高德地图</a>'
}).addTo(map);
tiles.on('tileerror',()=>{$('tileStatus').textContent='部分高德地图图块加载失败，可点击下方链接打开高德查看。';});
tiles.on('loading',()=>{$('tileStatus').textContent='';});

// Competition GPS values stay in WGS84. Only the display layer uses GCJ-02.
function toAmap([lon,lat]){
 if(lon<72.004||lon>137.8347||lat<.8293||lat>55.8271)return [lon,lat];
 const x=lon-105,y=lat-35,pi=Math.PI;
 const wave=(v,a,b,c,d)=>(a*Math.sin(v*b*pi)+c*Math.sin(v*d*pi))*2/3;
 const common=wave(x,20,6,20,2);
 const north=-100+2*x+3*y+.2*y*y+.1*x*y+.2*Math.sqrt(Math.abs(x))+common+wave(y,20,1,40,1/3)+wave(y,160,1/12,320,1/30);
 const east=300+x+2*y+.1*x*x+.1*x*y+.1*Math.sqrt(Math.abs(x))+common+wave(x,20,1,40,1/3)+wave(x,150,1/12,300,1/30);
 const rad=lat*pi/180,e2=.006693421622965943,axis=6378245,m=1-e2*Math.sin(rad)**2;
 return [lon+east*180*Math.sqrt(m)/(axis*Math.cos(rad)*pi),lat+north*180*m**1.5/(axis*(1-e2)*pi)];
}
function fromAmap(lon,lat){
 let x=lon,y=lat;
 for(let i=0;i<4;i++){const [gx,gy]=toAmap([x,y]);x+=lon-gx;y+=lat-gy;}
 return [x,y];
}
const overlay=L.layerGroup().addTo(map);
const routeKey=()=>['station-plan-v1',$('city').selectedIndex,$('car').value,direction].join('-');
let trip, indices=[], trackKm=[];
function matchTrack(points){
 let previous=-1;
 return points.map(point=>{
   let nearest=-1,best=.12;
   for(let i=previous+1;i<trip.path.length;i++){
     const gap=km(...point,...trip.path[i]);
     if(gap<best){best=gap;nearest=i;}
   }
   if(nearest>=0)previous=nearest;
   return nearest;
 });
}
function valid(points){return Array.isArray(points)&&points.length>=2&&points.every((p,i)=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)&&Math.abs(p[0])<=180&&Math.abs(p[1])<=85&&(i===0||km(...p,...points[i-1])>.01));}
function vehicle(){
 if(!data)return;
 let saved;try{saved=JSON.parse(localStorage.getItem(routeKey()));}catch{}
 trip=window.recordedTrips[$('car').value][direction];
 const custom=valid(saved);
 stops=custom?saved:trip.marks.map(index=>trip.path[index]);
 indices=custom?matchTrack(stops):trip.marks;
 trackKm=[0];
 for(let i=1;i<trip.path.length;i++)trackKm.push(trackKm[i-1]+km(...trip.path[i-1],...trip.path[i]));
 $('tripInfo').textContent=trip.start+' — '+trip.end.slice(11)+' · '+trackKm.at(-1).toFixed(1)+' km · '+trip.path.length+' 个 GPS 采样点';
 $('stopInfo').textContent=custom?'本机自定义站序 · '+stops.length+' 站':'实测行程 · '+stops.length+' 个编号点（含起终点）。中途点由低速停留推定，可能包含路口停车。';
 $('mapCity').textContent=cities[$('city').selectedIndex]+' · '+(direction?'返程':'去程');
 $('msg').textContent=valid(saved)?'已载入本机站序':'已载入实测行程停靠点';
 $('points').value=stops.map(p=>p.join(',')).join('\n');
 $('from').replaceChildren(...stops.slice(0,-1).map((_,i)=>new Option('站点 '+(i+1),i)));
 targets();predict();
}
function targets(){
 const origin=number('from');
 $('to').replaceChildren(...stops.slice(origin+1).map((_,i)=>new Option('站点 '+(origin+i+2),origin+i+1)));
 selectTrip();
}
function selectTrip(){
 const start=number('from'),end=number('to'),coords=stops.map(point=>toAmap(point).reverse());
 const location=toAmap(stops[end]).join(',');
 $('amapLink').href='https://uri.amap.com/marker?'+new URLSearchParams({position:location,name:'目标站点 '+(end+1),coordinate:'gaode',src:'公交站间智调'});
 overlay.clearLayers();
 const measured=trip.path.map(point=>toAmap(point).reverse());
 L.polyline(measured,{color:'#526e8b',weight:4,opacity:.72}).addTo(overlay);
 const onTrack=indices.slice(start,end+1).every(index=>index>=0);
 if(onTrack)L.polyline(measured.slice(indices[start],indices[end]+1),{color:'#006bec',weight:5}).addTo(overlay);
 $('trackStatus').textContent=onTrack?'蓝线为所选区间的实测 GPS 轨迹':'所选站点偏离本次实测轨迹，仅显示原车轨迹';
 coords.forEach((point,i)=>L.marker(point,{icon:L.divIcon({className:'station '+(i===start?'start':i===end?'end':''),html:String(i+1),iconSize:[26,26]}),title:'站点 '+(i+1)}).addTo(overlay).bindTooltip('站点 '+(i+1)));
 map.fitBounds(L.latLngBounds(coords.concat(measured)),{padding:[32,32],maxZoom:17});
 $('coords').textContent=($('msg').textContent.includes('示例')?'示例站序 · ':'')+'站点 '+(start+1)+'（'+stops[start].join(', ')+'） → 站点 '+(end+1)+'（'+stops[end].join(', ')+'）';
 $('outputs').textContent='站间区间已更新，请运行预测。';
}
$('save').onclick=()=>{
 const pts=$('points').value.trim().split(/\r?\n/).map(line=>line.trim().split(/[,，\s]+/).map(v=>v===''?NaN:Number(v)));
 if(!valid(pts)){ $('msg').textContent='至少设置两站，检查经纬度及相邻站间距（须大于10米）。';return;}
 try{localStorage.setItem(routeKey(),JSON.stringify(pts));}catch{$('msg').textContent='浏览器未能保存站序。';return;}
 vehicle();
};
map.on('click',e=>{if($('editor').open&&data){const p=e.latlng;$('points').value=[$('points').value.trim(),fromAmap(p.lng,p.lat).map(v=>v.toFixed(6)).join(',')].filter(Boolean).join('\n');$('msg').textContent='已追加坐标，点击保存生效。';}});
$('from').onchange=targets;$('to').onchange=selectTrip;
for(const id of ['soc','reserve'])$(id).oninput=()=>{$('outputs').textContent='参数已修改，请重新运行预测。';};
document.querySelectorAll('.tabs button').forEach((b,i)=>b.onclick=()=>{if(!data)return;direction=i;document.querySelectorAll('.tabs button').forEach((t,j)=>t.setAttribute('aria-pressed',i===j));vehicle();});
load();



$('restore').onclick=()=>{
 if(!data)return;
 try{localStorage.removeItem(routeKey());}catch{$('msg').textContent='无法修改本机站序。';return;}
 vehicle();
};




