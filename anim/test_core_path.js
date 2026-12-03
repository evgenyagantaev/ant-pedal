// АРХ 5A.1 (сенсор «память пути», без камеры): тест ядра. node test_core_path.js
const fs=require('fs');const html=fs.readFileSync(__dirname+'/ants_arch4.html','utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,P,NoCameraLog}=new Function(core+';return {Colony,P,NoCameraLog};')();
let fail=0;const chk=(name,ok,info)=>{console.log((ok?'ok  ':'FAIL')+' '+name+(info!==undefined?'  '+info:''));if(!ok)fail++};
const mean=a=>a.reduce((p,q)=>p+q,0)/a.length;
chk('окно корреляции K=60 (камера и память пути)',P.K===60,'K='+P.K);
const cam0=new Colony(1000,{adaptive:true,reg4c:true});chk('камера использует то же окно K',cam0.Kwin===60,'Kwin='+cam0.Kwin);
const path0=new Colony(1000,{adaptive:true,reg4c:true,path:true});chk('память пути использует то же окно K',path0.Kwin===60,'Kwin='+path0.Kwin);
// 1. камера в режиме 5A.1 недоступна: заглушка бросает ошибку на любое обращение, за целый прогон обращений не было
const c=new Colony(1000,{adaptive:true,reg4c:true,path:true});
let threw=false;try{c.occBins.get(0)}catch(e){threw=true}
chk('заглушка камеры бросает ошибку при обращении',threw);
NoCameraLog.hits=0;
for(let t=0;t<2500;t++)c.step();
chk('за 2500 тиков коррелятор не обратился к камере',NoCameraLog.hits===0,'обращений: '+NoCameraLog.hits);
chk('отчёты муравьёв накопились',c.repBins.size>0&&c.repAll.size>0);
// 2. камера не используется как скрытый вход: occAcc тоже заглушка
let t2=false;try{c.occAcc[0]}catch(e){t2=true}chk('occAcc — заглушка',t2);
// 3. режим камеры не изменился (прежний результат для сида 1000 на 3000 тиков)
const cc=new Colony(1000,{adaptive:true,reg4c:true});for(let t=0;t<3000;t++)cc.step();
const ref=JSON.parse(fs.existsSync(__dirname+'/ref_camera_1000.json')?fs.readFileSync(__dirname+'/ref_camera_1000.json','utf8'):'null');
if(ref){chk('камера: траектория совпадает с эталоном',JSON.stringify(cc.foodHist.slice(0,3000))===JSON.stringify(ref.food)&&cc.pedalEst===ref.pedalEst)}
else{fs.writeFileSync(__dirname+'/ref_camera_1000.json',JSON.stringify({food:cc.foodHist.slice(0,3000),pedalEst:cc.pedalEst}));console.log('эталон камеры записан')}
// 4. качество: 8 сидов, 4000 тиков, педаль находится и держится, ложных педалей в контроле мало
const SEEDS=[1000,1001,1002,1003,1004,1005,1006,1007];const R={disc:[],bel:[],food:[],ctrl:[]};
for(const s of SEEDS){
 const k=new Colony(s,{adaptive:true,reg4c:true,path:true});let first=null,ok=0;
 for(let t=0;t<4000;t++){k.step();if(first==null&&k.pedalEst===k.zpl[0])first=t;if(t>=1500&&k.pedalEst===k.zpl[0])ok++}
 R.disc.push(first==null?4000:first);R.bel.push(ok/2500);R.food.push(mean(k.foodHist.slice(1500,4000)));
 const q=new Colony(s+100,{adaptive:true,reg4c:true,path:true,control:true,controlRate:2.2});let fp=0;for(let t=0;t<4000;t++){q.step();if(t>=1500&&q.pedalEst>=0)fp++}R.ctrl.push(fp/2500);
}
const d=R.disc.slice().sort((a,b)=>a-b)[4];
console.log('5A.1: обнаружение (медиана) '+d+', верное убеждение '+mean(R.bel).toFixed(3)+', еда '+mean(R.food).toFixed(2)+', ложная педаль в контроле '+mean(R.ctrl).toFixed(3));
chk('обнаружение до 1500 тиков (медиана)',d<=1500);chk('верное убеждение ≥ 90%',mean(R.bel)>=0.9);chk('еда ≥ 2.0',mean(R.food)>=2.0);chk('ложных педалей в контроле < 5%',mean(R.ctrl)<0.05);
// 5. часы муравья: ошибка 3% не ломает (а 10% — известный предел, не проверяется здесь)
const k3=new Colony(1001,{adaptive:true,reg4c:true,path:true,clkSigma:0.03});let f3=null;for(let t=0;t<3000;t++){k3.step();if(f3==null&&k3.pedalEst===k3.zpl[0])f3=t}
chk('с ошибкой часов 3% педаль находится',f3!=null,'за '+f3);
console.log(fail?'ПРОВАЛЕНО: '+fail:'все проверки пройдены');process.exit(fail?1:0);
