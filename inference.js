const km=(x,y,a,b)=>111.195*Math.hypot((x-a)*Math.cos((y+b)*Math.PI/360),y-b);
const clip=(n,a,b)=>Math.min(b,Math.max(a,n));
function findSimilar(data,car,ox,oy,lon,lat,soc,distance){
 const cos2=Math.cos(oy*Math.PI/180)**2;
 let best=null, bestScore=Infinity;
 for(const row of data.cars[car]){
   const f=row[0],start=km(ox,oy,f[2],f[3]),end=km(lon,lat,f[4],f[5]);
   const aligned=(lon-ox)*(f[4]-f[2])*cos2+(lat-oy)*(f[5]-f[3])>0;
   if(!aligned||start>=3||end>=3||distance>3*row[3]||distance<.01)continue;
   const score=start+end+.055*Math.abs(f[0]-soc)+.4*Math.abs(distance-row[3]);
   if(score<bestScore){best=row;bestScore=score;}
 }
 return best;
}
function estimate(data,car,direction,[ox,oy],[lon,lat],soc,interval){
 const distance=km(ox,oy,lon,lat);
 const departure=interval && data.departures?.[car]?.[direction]?.[interval.origin];
 const row=departure||findSimilar(data,car,ox,oy,lon,lat,soc,distance);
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

if(typeof module!=='undefined')module.exports={estimate,km};
