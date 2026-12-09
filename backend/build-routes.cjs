/* Specialize the existing models for the recorded station intervals.
   SOC remains continuous; custom coordinates use the complete model. */
const fs=require('node:fs');
const path=require('node:path');
const root=path.resolve(__dirname,'..');
function read(file){return JSON.parse(fs.readFileSync(path.join(root,file),'utf8').split(/=(.*)/s)[1]);}
const trips=read('trips.js');
function branch(node,f,thresholds){
  while(Array.isArray(node)){
    const [feature,cut,left,right]=node;
    if(feature===0){
      thresholds.add(cut);
      return [cut,branch(left,f,thresholds),branch(right,f,thresholds)];
    }
    node=f[feature]<=cut?left:right;
  }
  return node;
}
function evaluate(tree,soc){while(Array.isArray(tree))tree=soc<=tree[0]?tree[1]:tree[2];return tree;}
function profile(model,row,leg,i,j){
  const [original,stat,base]=row,f=original.slice(),s=stat.slice();
  f[1]=leg.seconds[j]-leg.seconds[i];f.splice(2,4,...leg.path[i],...leg.path[j]);
  s[0]=Math.min(3,f[1]/7200);
  const thresholds=new Set();
  const forest=model.trees.map(t=>branch(t,f,thresholds));
  const cuts=[...thresholds].filter(v=>v>=0&&v<100).sort((a,b)=>a-b).concat(100);
  const steps=[];
  for(const cut of cuts){
    const sum=forest.reduce((v,t)=>v+evaluate(t,cut),0)*model.weight;
    if(steps.length&&steps.at(-1)[1]===sum)steps.at(-1)[0]=cut;
    else steps.push([cut,sum]);
  }
  const offsets=base.map((v,k)=>{
    for(let n=0;n<5;n++)if(n!==2)v+=model.W[k][n]*Math.max(-5,Math.min(5,(s[n]-model.sm[n])/model.ss[n]));
    return v;
  });
  return {steps,offsets};
}
for(let city=0;city<5;city++){
  const model=read('city'+city+'.js');
  const bundle={city:model.city,b:model.b,v:model.v,weights:model.W.map(w=>w[2]),scale:(1-model.weight)*model.scale,mean:model.sm[2],std:model.ss[2],vehicles:{}};
  for(const car of Object.keys(model.cars)){
    bundle.vehicles[car]=trips[car].map((leg,direction)=>({...leg,profiles:leg.marks.slice(0,-1).map((i,k)=>profile(model,model.departures[car][direction][i],leg,i,leg.marks[k+1]))}));
  }
  fs.mkdirSync(path.join(root,'routes'),{recursive:true});
  const {vehicles,...parameters}=bundle;
  for(const [car,legs] of Object.entries(vehicles)){
    fs.writeFileSync(path.join(root,'routes','bus'+car+'.js'),
      'window.busRoutes['+car+']='+JSON.stringify({...parameters,legs}));
  }
}
