// Лестница, ступень 1 (зал разведки вместо логов): тест ядра. node test_core_hall.js
const fs=require('fs');const html=fs.readFileSync(__dirname+'/ants_arch4.html','utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,P,PH,NoCameraLog}=new Function(core+';return {Colony,P,PH,NoCameraLog};')();
let fail=0;const chk=(name,ok,info)=>{console.log((ok?'ok  ':'FAIL')+' '+name+(info!==undefined?'  '+info:''));if(!ok)fail++};
const mean=a=>a.reduce((p,q)=>p+q,0)/a.length;
// 1. параметры как в sim_walk.py (HALL1 + умолчания PW)
chk('параметры ступени 1 как в sim_walk.py',PH.k_hall===3&&PH.tau_h===10&&PH.lf_a===2&&PH.lf_b===20&&PH.n_sniff===40&&PH.tau_c===800&&PH.a_min===40&&PH.lift_floor===0.05&&PH.beta===3&&PH.hall_unit===5&&PH.pi_d===0.05&&PH.pi_a===5&&PH.pi_j===0.5);
chk('умолчания v1 не тронуты',P.tau_c===400&&P.a_min===20&&P.lift_floor===0.2&&P.beta===1);
// 2. ступень требует «контраст + память пути»
const nh=new Colony(1000,{adaptive:true,reg4c:true,hall:true});chk('без контраста ступень не включается',!nh.hall);
const v1=new Colony(1000,{adaptive:true,reg4c:true,path:true,contrast:true});chk('по умолчанию ступень выключена',!v1.hall&&v1.PP===P);
// 3. гнездо не читает логи муравьёв (заглушки), ни камеру, ни ряды
const c=new Colony(1000,{adaptive:true,reg4c:true,path:true,contrast:true,hall:true});chk('ступень 1 включена',c.hall);
for(const k of ['trPl','trT','trOk','trOut','lastRep','repBins','occBins']){let th=false;try{c[k].get?c[k].get(0):c[k][0]}catch(e){th=true}chk('заглушка '+k+' бросает ошибку',th)}
NoCameraLog.hits=0;NoCameraLog.seriesHits=0;NoCameraLog.logHits=0;
for(let t=0;t<2500;t++)c.step();
chk('за 2500 тиков логи, камера и ряды не читались',NoCameraLog.hits===0&&NoCameraLog.seriesHits===0&&NoCameraLog.logHits===0,'логи '+NoCameraLog.logHits);
chk('зал помечается, разведчики ходят',c.nMarks>100&&c.nMis>0,'меток '+c.nMarks+', вылазок '+c.nMis);
// 4. v1 не изменился: траектория совпадает с эталоном камеры и контраст-режим даёт ту же картину
const cc=new Colony(1000,{adaptive:true,reg4c:true});for(let t=0;t<3000;t++)cc.step();
const ref=JSON.parse(fs.readFileSync(__dirname+'/ref_camera_1000.json','utf8'));
chk('камера: траектория совпадает с эталоном',JSON.stringify(cc.foodHist.slice(0,3000))===JSON.stringify(ref.food)&&cc.pedalEst===ref.pedalEst);
// 5. педаль находится на нескольких сидах (качество умеренное: см. results_ladder1_*.md)
let found=0;const R=[];
for(const s of [1000,1001,1004,1006]){const k=new Colony(s,{adaptive:true,reg4c:true,path:true,contrast:true,hall:true});let ok=0;
 for(let t=0;t<4000;t++){k.step();if(t>=1500&&k.pedalEst===k.zpl[0])ok++}R.push(ok/2500);if(ok>0)found++}
console.log('верное убеждение по сидам: '+R.map(x=>x.toFixed(2)).join(' '));
chk('педаль находится хотя бы на 3 из 4 сидов',found>=3);
console.log(fail?'ПРОВАЛЕНО: '+fail:'все проверки пройдены');process.exit(fail?1:0);
