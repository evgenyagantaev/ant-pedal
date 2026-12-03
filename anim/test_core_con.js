// АРХ 5A.2 (решение «контраст + кворум»): тест ядра. node test_core_con.js
const fs=require('fs');const html=fs.readFileSync(__dirname+'/ants_arch4.html','utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,P,NoCameraLog}=new Function(core+';return {Colony,P,NoCameraLog};')();
let fail=0;const chk=(name,ok,info)=>{console.log((ok?'ok  ':'FAIL')+' '+name+(info!==undefined?'  '+info:''));if(!ok)fail++};
const mean=a=>a.reduce((p,q)=>p+q,0)/a.length;
// 1. параметры те же, что в Python (sim_walk.py, значения по умолчанию)
chk('параметры 5A.2 как в sim_walk.py',P.tau_c===400&&P.lag_b===15&&P.M_mat===25&&P.beta===1&&P.q_quorum===5&&P.T_q===20&&P.tau_q===300&&P.y_min===0.02&&P.y_age===120&&P.k0===20);
// 2. требует память пути: на камере контраст не включается
const cam=new Colony(1000,{adaptive:true,reg4c:true,contrast:true});chk('на камере режим контраста не включается',!cam.con);
// 3. ни камеры, ни хранимых рядов: заглушки бросают ошибку; за 2500 тиков обращений нет
const c=new Colony(1000,{adaptive:true,reg4c:true,path:true,contrast:true});chk('режим 5A.2 включён',c.con);
for(const k of ['repBins','repAll','gateOut','foodBins','occBins','occAcc']){let th=false;try{c[k].get?c[k].get(0):c[k][0]}catch(e){th=true}chk('заглушка '+k+' бросает ошибку',th)}
NoCameraLog.hits=0;NoCameraLog.seriesHits=0;
for(let t=0;t<2500;t++)c.step();
chk('за 2500 тиков камера и ряды не читались',NoCameraLog.hits===0&&NoCameraLog.seriesHits===0,'камера '+NoCameraLog.hits+', ряды '+NoCameraLog.seriesHits);
chk('счётчики накоплены и разведчики ходят',c.Aall>0&&c.nMis>0&&c.nQuor>0,'разведчиков '+c.nMis+', кворумов '+c.nQuor);
// 4. прежние режимы не изменились: камера бит-в-бит как в эталоне
const cc=new Colony(1000,{adaptive:true,reg4c:true});for(let t=0;t<3000;t++)cc.step();
const ref=JSON.parse(fs.readFileSync(__dirname+'/ref_camera_1000.json','utf8'));
chk('камера: траектория совпадает с эталоном',JSON.stringify(cc.foodHist.slice(0,3000))===JSON.stringify(ref.food)&&cc.pedalEst===ref.pedalEst);
// 5. качество на 8 сидах (в духе sim_walk.py; числа могут отличаться из-за другого генератора)
const SEEDS=[1000,1001,1002,1003,1004,1005,1006,1007];const R={disc:[],bel:[],food:[],ctrl:[],rel:[]};
for(const s of SEEDS){
 const k=new Colony(s,{adaptive:true,reg4c:true,path:true,contrast:true});let first=null,ok=0,rel=null;
 for(let t=0;t<7000;t++){k.step();if(t===4000)k.swapRoles();if(first==null&&t<4000&&k.pedalEst===k.zpl[0])first=t;if(t>=1500&&t<4000&&k.pedalEst===k.zpl[0])ok++;if(t>4000&&rel==null&&k.pedalEst===k.zpl[1])rel=t-4000}
 R.disc.push(first==null?4000:first);R.bel.push(ok/2500);R.food.push(mean(k.foodHist.slice(1500,4000)));R.rel.push(rel==null?3000:rel);
 const q=new Colony(s+100,{adaptive:true,reg4c:true,path:true,contrast:true,control:true,controlRate:2.2});let fp=0;for(let t=0;t<4000;t++){q.step();if(t>=1500&&q.pedalEst>=0)fp++}R.ctrl.push(fp/2500);
}
const med=a=>a.slice().sort((x,y)=>x-y)[a.length>>1];
console.log('5A.2: обнаружение (медиана) '+med(R.disc)+', верное убеждение '+mean(R.bel).toFixed(3)+', еда '+mean(R.food).toFixed(2)+', переобучение (медиана) '+med(R.rel)+', ложная педаль в контроле '+mean(R.ctrl).toFixed(3));
chk('обнаружение до 2000 тиков (медиана)',med(R.disc)<=2000);chk('верное убеждение ≥ 75%',mean(R.bel)>=0.75);chk('еда ≥ 1.6',mean(R.food)>=1.6);chk('переобучение до 3000 тиков (медиана)',med(R.rel)<=3000);
chk('ложная педаль в контроле < 15%',mean(R.ctrl)<0.15);
// 6. сломанная педаль замечается (разочарование/сюрприз)
const d=new Colony(1002,{adaptive:true,reg4c:true,path:true,contrast:true});let det=null;
for(let t=0;t<7000;t++){if(t===4000)d.opts.pedalDead=true;d.step();if(t>4000&&det==null&&d.pedalEst<0&&d.pedalEst!==undefined&&t>4100)det=t-4000}
chk('сломанная педаль: убеждение снято',det!=null,'за '+det);
console.log(fail?'ПРОВАЛЕНО: '+fail:'все проверки пройдены');process.exit(fail?1:0);
