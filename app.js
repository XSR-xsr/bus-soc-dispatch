const $=id=>document.getElementById(id);
const number=id=>Number($(id).value);
let requestId=0;
async function predict(){
 if(!data||!$('form').reportValidity())return;
 const job=++requestId, state=version, car=$('car').value, dir=direction;
 let arrival=number('soc'),distance=0,seconds=0;
 const limit=number('reserve'),start=number('from'),end=number('to');
 for(let i=start;i<end;i++){
   const a=indices[i],b=indices[i+1];
   const interval=a>=0&&b>a?{origin:a,seconds:trip.seconds[b]-trip.seconds[a],distance:trackKm[b]-trackKm[a]}:null;
   let leg;
   if(measuredStops){
     const profile=trip.profiles[i],socFeature=clip((arrival/100-data.mean)/data.std,-5,5);
     const trees=profile.steps.find(([cut])=>arrival<=cut)[1];
     let neural=data.b;
     profile.offsets.forEach((offset,k)=>{neural+=Math.max(0,offset+data.weights[k]*socFeature)*data.v[k];});
     leg={arrival:clip(arrival-trees-neural*data.scale,0,100),...interval};
   }else{
     $('outputs').textContent='正在匹配自定义站点…';
     let full;
     try{full=await fullModel($('city').selectedIndex);}catch{
       if(job===requestId&&state===version)$('outputs').textContent='完整模型加载失败，请重新运行预测。';
       return;
     }
     if(job!==requestId||state!==version)return;
     leg=estimate(full,car,dir,stops[i],stops[i+1],arrival,interval);
   }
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
window.busRoutes=[];
const requests=new Map();
function asset(key,url,read){
 if(requests.has(key))return requests.get(key);
 const pending=new Promise((resolve,reject)=>{
   const tag=document.createElement('script');tag.src=url;
   tag.onload=()=>{const value=read();tag.remove();value?resolve(value):reject(new Error(url));};
   tag.onerror=()=>{tag.remove();reject(new Error(url));};document.head.append(tag);
 }).catch(error=>{requests.delete(key);throw error;});
 requests.set(key,pending);return pending;
}
const busData=id=>asset('bus'+id,'routes/bus'+id+'.js',()=>window.busRoutes[id]);
const fullModel=i=>asset('full'+i,'city'+i+'.js',()=>window.cityData?.city===cities[i]&&window.cityData);
let warmupScheduled=false;
function warmOtherCities(){
 if(warmupScheduled)return;
 const connection=navigator.connection;
 if(connection?.saveData||['slow-2g','2g','3g'].includes(connection?.effectiveType))return;
 warmupScheduled=true;
 const remaining=cities.map((_,i)=>i*5+1).filter(id=>!window.busRoutes[id]);
 function next(){
   if(!remaining.length)return;
   const run=async()=>{
     if(document.visibilityState==='hidden'){
       document.addEventListener('visibilitychange',next,{once:true});
       return;
     }
     const idx=remaining.shift();
     try{await busData(idx);}catch{} // An explicit click can retry.
     next();
   };
   if(window.requestIdleCallback)requestIdleCallback(run,{timeout:2000});
   else setTimeout(run,150);
 }
 setTimeout(next,400);
}
async function load(){
 const idx=$('city').selectedIndex;
 if(data?.city===cities[idx])return;
 document.querySelectorAll('#cities button').forEach((button,i)=>button.setAttribute('aria-pressed',i===idx));
 $('car').replaceChildren();
 for(let n=1;n<=5;n++){
   const id=idx*5+n;
   $('car').add(new Option('车辆 '+String(id).padStart(2,'0')+(idx===4?' · 复赛 '+String(n).padStart(2,'0'):''),id));
 }
 loadVehicle();
}
async function loadVehicle(){
 const token=++version,id=number('car');
 data=null;
 $('outputs').textContent='正在加载车辆 '+id+' 的线路…';
 try{
   const next=window.busRoutes[id]||await busData(id);
   if(token!==version)return;
   data=next;vehicle();warmOtherCities();
 }catch{if(token===version)$('outputs').textContent='线路加载失败，请重新选择城市或车辆。';}
}
$('city').onchange=load;$('car').onchange=loadVehicle;$('form').onsubmit=e=>{e.preventDefault();predict();};

let data, version=0, direction=0, stops=[];
const cities=['无锡','杭州','本溪','重庆','株洲'];
let map,overlay,mapVisible=false,mapLoading=false,rendered=null;
async function showMap(){
 if(mapLoading)return;
 mapLoading=true;
 try{
   if(!map){
     if(!$('mapStyles')){
       const link=document.createElement('link');link.id='mapStyles';link.rel='stylesheet';link.href='vendor/leaflet.css';document.head.append(link);
     }
     await asset('leaflet','vendor/leaflet.js',()=>window.L);
     map=L.map('map',{scrollWheelZoom:false,preferCanvas:true,zoomAnimation:false,fadeAnimation:false,markerZoomAnimation:false});
     const tiles=L.tileLayer('https://webrd{s}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}',{
       subdomains:['01','02','03','04'],maxZoom:18,keepBuffer:1,updateWhenIdle:true,attribution:'© <a href="https://www.amap.com/" target="_blank" rel="noopener">高德地图</a>'
     }).addTo(map);
     tiles.on('tileerror',()=>{$('tileStatus').textContent='部分高德地图图块加载失败，可点击下方链接打开高德查看。';});
     tiles.on('loading',()=>{$('tileStatus').textContent='';});
     overlay=L.layerGroup().addTo(map);
     map.on('click',e=>{if($('editor').open&&data){const p=e.latlng;$('points').value=[$('points').value.trim(),fromAmap(p.lng,p.lat).map(v=>v.toFixed(6)).join(',')].filter(Boolean).join('\n');$('msg').textContent='已追加坐标，点击保存生效。';}});
   }
   if(mapVisible&&data){setupRoute();drawSelection();}
 }catch{$('tileStatus').textContent='地图资源加载失败，点击地图区域重试。';}
 finally{mapLoading=false;}
}
$('map').addEventListener('click',()=>{if(!map)showMap();});
if('IntersectionObserver' in window){
 const observer=new IntersectionObserver(entries=>{
   mapVisible=entries[entries.length-1].isIntersecting;
   if(mapVisible)showMap();
 },{rootMargin:'80px'});
 observer.observe($('map'));
}else{mapVisible=true;showMap();}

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

const routeKey=()=>['station-plan-v1',$('city').selectedIndex,$('car').value,direction].join('-');
let trip, measuredStops, measured=[], selectionLine, markers=[], indices=[], trackKm=[];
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
 trip=data.legs[direction];rendered=null;
 const custom=valid(saved);
 measuredStops=!custom;
 stops=custom?saved:trip.marks.map(index=>trip.path[index]);
 indices=custom?matchTrack(stops):trip.marks;
 trackKm=[0];
 for(let i=1;i<trip.path.length;i++)trackKm.push(trackKm[i-1]+km(...trip.path[i-1],...trip.path[i]));
 $('tripInfo').textContent=trip.start+' — '+trip.end.slice(11)+' · '+trackKm[trackKm.length-1].toFixed(1)+' km · '+trip.path.length+' 个 GPS 采样点';
 $('stopInfo').textContent=custom?'本机自定义站序 · '+stops.length+' 站':'实测行程 · '+stops.length+' 个编号点（含起终点）。中途点由低速停留推定，可能包含路口停车。';
 $('mapCity').textContent=cities[$('city').selectedIndex]+' · '+(direction?'返程':'去程');
 $('msg').textContent=valid(saved)?'已载入本机站序':'已载入实测行程停靠点';
 $('points').value=stops.map(p=>p.join(',')).join('\n');
 $('from').replaceChildren(...stops.slice(0,-1).map((_,i)=>new Option('站点 '+(i+1),i)));
 if(mapVisible&&map)setupRoute();
 targets();predict();
}
function targets(){
 const origin=number('from');
 $('to').replaceChildren(...stops.slice(origin+1).map((_,i)=>new Option('站点 '+(origin+i+2),origin+i+1)));
 selectTrip();
}
function setupRoute(){
 if(rendered===stops)return;
 rendered=stops;measured=trip.path.map(point=>toAmap(point).reverse());
 overlay.clearLayers();
 L.polyline(measured,{color:'#526e8b',weight:4,opacity:.72}).addTo(overlay);
 selectionLine=L.polyline([],{color:'#006bec',weight:5}).addTo(overlay);
 const coords=stops.map(point=>toAmap(point).reverse());
 markers=coords.map((point,i)=>L.marker(point,{icon:L.divIcon({className:'station',html:String(i+1),iconSize:[26,26]}),title:'站点 '+(i+1)}).addTo(overlay).bindTooltip('站点 '+(i+1)));
 map.fitBounds(L.latLngBounds(coords.concat(measured)),{padding:[32,32],maxZoom:17,animate:false});
}
function drawSelection(){
 const start=number('from'),end=number('to');
 const onTrack=indices.slice(start,end+1).every(index=>index>=0);
 selectionLine.setLatLngs(onTrack?measured.slice(indices[start],indices[end]+1):[]);
 markers.forEach((marker,i)=>{const el=marker.getElement();el.classList.toggle('start',i===start);el.classList.toggle('end',i===end);});
 }
function selectTrip(){
 ++requestId;
 if(!data)return;
 const start=number('from'),end=number('to');
 const location=toAmap(stops[end]).join(',');
 $('amapLink').href='https://uri.amap.com/marker?'+new URLSearchParams({position:location,name:'目标站点 '+(end+1),coordinate:'gaode',src:'公交站间智调'});
 const onTrack=indices.slice(start,end+1).every(index=>index>=0);
 $('trackStatus').textContent=onTrack?'蓝线为所选区间的实测 GPS 轨迹':'所选站点偏离本次实测轨迹，仅显示原车轨迹';
 if(mapVisible&&map)drawSelection();
 $('coords').textContent=($('msg').textContent.includes('示例')?'示例站序 · ':'')+'站点 '+(start+1)+'（'+stops[start].join(', ')+'） → 站点 '+(end+1)+'（'+stops[end].join(', ')+'）';
 $('outputs').textContent='站间区间已更新，请运行预测。';
}
$('save').onclick=()=>{
 const pts=$('points').value.trim().split(/\r?\n/).map(line=>line.trim().split(/[,，\s]+/).map(v=>v===''?NaN:Number(v)));
 if(!valid(pts)){ $('msg').textContent='至少设置两站，检查经纬度及相邻站间距（须大于10米）。';return;}
 try{localStorage.setItem(routeKey(),JSON.stringify(pts));}catch{$('msg').textContent='浏览器未能保存站序。';return;}
 vehicle();
};

$('from').onchange=targets;$('to').onchange=selectTrip;
for(const id of ['soc','reserve'])$(id).oninput=()=>{++requestId;$('outputs').textContent='参数已修改，请重新运行预测。';};
document.querySelectorAll('.tabs button').forEach((b,i)=>b.onclick=()=>{if(!data||i===direction)return;direction=i;document.querySelectorAll('.tabs button').forEach((t,j)=>t.setAttribute('aria-pressed',i===j));vehicle();});
for(const [i,cityName] of cities.entries()){
 const button=document.createElement('button');button.type='button';button.textContent=cityName;
 if(matchMedia('(hover:hover)').matches)button.onpointerenter=()=>busData(i*5+1).catch(()=>{});
 button.onclick=()=>{$('city').selectedIndex=i;load();};$('cities').append(button);
}
load();



$('restore').onclick=()=>{
 if(!data)return;
 try{localStorage.removeItem(routeKey());}catch{$('msg').textContent='无法修改本机站序。';return;}
 vehicle();
};




