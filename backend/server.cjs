'use strict';
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');
const { estimate, km } = require('../inference.js');

function loadAsset(name, prefix) {
  const text = fs.readFileSync(path.join(__dirname, '..', name), 'utf8').trim();
  if (!text.startsWith(prefix)) throw new Error('模型资源格式异常 ' + name);
  return JSON.parse(text.slice(prefix.length));
}
const trips = loadAsset('trips.js', 'window.recordedTrips=');
const models = Array.from({length: 5}, (_, id) => loadAsset('city' + id + '.js', 'window.cityData='));
const cities = models.map(m => ({city: m.city, vehicles: Object.keys(m.cars).map(Number)}));

function predict({city, vehicle, direction=0, from, to, soc, reserve=20}) {
  const data = models.find(m => m.city === city);
  if (!data || !Number.isInteger(vehicle) || !Object.hasOwn(data.cars, vehicle)) throw Error('请检查城市和车辆编号');
  if (![0,1].includes(direction)) throw Error('direction 应为 0 或 1');
  const trip = trips[vehicle][direction];
  if (![from,to].every(Number.isInteger) || from<1 || from>=to || to>trip.marks.length) throw Error('请按行驶顺序选择站号');
  if (!Number.isFinite(soc) || soc<0 || soc>100 || !Number.isFinite(reserve) || reserve<=0 || reserve>=100) throw Error('请检查 SOC 与补能阈值');
  let arrival=soc, distance=0, seconds=0, reached=from;
  for (let i=from-1; i<to-1; i++) {
    const a=trip.marks[i], b=trip.marks[i+1];
    let length=0;
    for(let k=a+1;k<=b;k++) length+=km(...trip.path[k-1],...trip.path[k]);
    const interval={origin:a, distance:length, seconds:trip.seconds[b]-trip.seconds[a]};
    const leg=estimate(data,vehicle,direction,trip.path[a],trip.path[b],arrival,interval);
    if(!leg) throw Error('缺少站点 '+(i+1)+' 的出站遥测');
    arrival=leg.arrival;distance+=leg.distance;seconds+=leg.seconds;reached=i+2;
    if(arrival<=0) break;
  }
  const advice=arrival<=0?'发车前安排补能':arrival<=reserve?'安排充电':'可继续运营';
  return {city,vehicle,direction,from,to,estimatedThroughStation:reached,arrivalSoc:reached===to?arrival:null,distanceKm:distance,seconds,advice};
}

if(require.main===module) {
  const server=http.createServer(async(req,res)=>{
    function send(status,value){res.writeHead(status,{'Content-Type':'application/json; charset=utf-8'});res.end(JSON.stringify(value));}
    if(req.method==='GET' && req.url==='/api/cities') return send(200,cities);
    if(req.method!=='POST' || req.url!=='/api/predict') return send(404,{error:'接口不存在'});
    try {
      const chunks=[];let size=0;
      for await(const chunk of req){size+=chunk.length;if(size>8192)return send(413,{error:'请求过大'});chunks.push(chunk);}
      send(200,predict(JSON.parse(Buffer.concat(chunks).toString('utf8'))));
    } catch(e){send(400,{error:e.message});}
  });
  server.listen(Number(process.env.PORT||8766),process.env.HOST||'127.0.0.1',()=>{
    const {address,port}=server.address();console.log('SOC API http://'+address+':'+port);
  });
}
module.exports={cities,predict};
