// АРХ 5B (склонности + педальный феромон + локальный кворум): тест ядра. node test_core_prop.js
const fs=require('fs');const html=fs.readFileSync(__dirname+'/ants_arch4.html','utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,P,P5B,NoCameraLog}=new Function(core+';return {Colony,P,P5B,NoCameraLog};')();
let fail=0;const chk=(name,ok,info)=>{console.log((ok?'ok  ':'FAIL')+' '+name+(info!==undefined?'  '+info:''));if(!ok)fail++};
const mean=a=>a.reduce((p,q)=>p+q,0)/a.length;const med=a=>a.slice().sort((x,y)=>x-y)[a.length>>1];
// 1. параметры те же, что в Python (run_5b.py F5 и значения по умолчанию sim_walk.py)
chk('параметры 5B как в run_5b.py',P5B.beta===2&&P5B.p_max===0.8&&P5B.tau_q===150&&P5B.lift_floor===0.05&&P5B.p_thr===0.15&&P5B.k0p===40&&P5B.tau_p===800&&P5B.gamma_p===5&&P5B.q_loc===2&&P5B.k_phq===2&&P5B.enc_r===2&&P5B.excl_pre===25&&P5B.base_min===1);
// 2. нужна память пути; прежние режимы не затронуты
const cam=new Colony(1000,{adaptive:true,reg4c:true,prop:true});chk('на камере режим 5B не включается',!cam.prp&&!cam.con);
const c52=new Colony(1000,{adaptive:true,reg4c:true,path:true,contrast:true});chk('5A.2 не затронут (prp выключен)',c52.con&&!c52.prp);
// 3. ни камеры, ни хранимых рядов, ни центральной таблицы контраста
const c=new Colony(1000,{adaptive:true,reg4c:true,path:true,prop:true});chk('режим 5B включён',c.prp&&c.con);
for(const k of ['repBins','repAll','gateOut','foodBins','occBins','occAcc','Ab','Fb']){let th=false;try{c[k].get?c[k].get(0):c[k][0]}catch(e){th=true}chk('заглушка '+k+' бросает ошибку',th)}
NoCameraLog.hits=0;NoCameraLog.seriesHits=0;
for(let t=0;t<2500;t++)c.step();
chk('за 2500 тиков камера, ряды и центральная таблица не читались',NoCameraLog.hits===0&&NoCameraLog.seriesHits===0,'камера '+NoCameraLog.hits+', ряды '+NoCameraLog.seriesHits);
chk('склонности накоплены, разведчики ходят, феромон есть',c.nMis>0&&c.nQuor>0&&Math.max(...c.Pf)>0,'разведчиков '+c.nMis+', кворумов '+c.nQuor);
// 4. камера бит-в-бит как в эталоне
const cc=new Colony(1000,{adaptive:true,reg4c:true});for(let t=0;t<3000;t++)cc.step();
const ref=JSON.parse(fs.readFileSync(__dirname+'/ref_camera_1000.json','utf8'));
chk('камера: траектория совпадает с эталоном',JSON.stringify(cc.foodHist.slice(0,3000))===JSON.stringify(ref.food)&&cc.pedalEst===ref.pedalEst);
// 5. качество на 8 сидах (настроечные 1000–1007; в духе Python, числа отличаются из-за другого генератора)
const R={disc:[],bel:[],food:[],ctrl:[],rel:[],found:0};
for(const s of [1000,1001,1002,1003,1004,1005,1006,1007]){
 const k=new Colony(s,{adaptive:true,reg4c:true,path:true,prop:true});let first=null,ok=0,rel=null;
 for(let t=0;t<7000;t++){k.step();if(t===4000)k.swapRoles();if(first==null&&t<4000&&k.pedalEst===k.zpl[0])first=t;if(t>=1500&&t<4000&&k.pedalEst===k.zpl[0])ok++;if(t>4000&&rel==null&&k.pedalEst===k.zpl[1])rel=t-4000}
 R.disc.push(first==null?4000:first);R.bel.push(ok/2500);R.food.push(mean(k.foodHist.slice(1500,4000)));R.rel.push(rel==null?3000:rel);
 const q=new Colony(s+100,{adaptive:true,reg4c:true,path:true,prop:true,control:true,controlRate:2.2});let fp=0;for(let t=0;t<4000;t++){q.step();if(t>=1500&&q.pedalEst>=0)fp++}R.ctrl.push(fp/2500);
}
console.log('5B (JS): обнаружение (медиана) '+med(R.disc)+', верное убеждение '+mean(R.bel).toFixed(3)+', еда '+mean(R.food).toFixed(2)+', переобучение (медиана) '+med(R.rel)+', ложная педаль в контроле '+mean(R.ctrl).toFixed(3));
chk('обнаружение до 2500 тиков (медиана)',med(R.disc)<=2500);chk('верное убеждение ≥ 50%',mean(R.bel)>=0.5);chk('еда ≥ 1.0',mean(R.food)>=1.0);chk('ложная педаль в контроле < 25%',mean(R.ctrl)<0.25);
console.log(fail?'ПРОВАЛЕНО: '+fail:'все проверки пройдены');process.exit(fail?1:0);
