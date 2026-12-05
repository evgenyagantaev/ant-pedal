// АРХ 5C (муравьи ничего не сообщают): тест ядра. node test_core_5c.js
const fs=require('fs');const html=fs.readFileSync(__dirname+'/ants_arch4.html','utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,Colony5C,P5,P5_OLD,P5_DEF,NoLogsLog,NoCameraLog}=new Function(core+';return {Colony,Colony5C,P5,P5_OLD,P5_DEF,NoLogsLog,NoCameraLog};')();
let fail=0;const chk=(name,ok,info)=>{console.log((ok?'ok  ':'FAIL')+' '+name+(info!==undefined?'  '+info:''));if(!ok)fail++};
const mean=a=>a.reduce((p,q)=>p+q,0)/a.length;
// 1. параметры как в sim_5c.py (PC по умолчанию)
const py=fs.readFileSync(__dirname+'/../sim_5c.py','utf8');
const pyOld=(py.match(/^OLD5C = dict\(([^)]*)\)/m)||[])[1]||'';
const oldBad=Object.keys(P5_OLD).filter(k=>{const m=pyOld.match(new RegExp('\\b'+k+'=([^,]+)'));if(!m)return true;let v=m[1].trim();v=v==='True'?true:v==='False'?false:/^["'].*["']$/.test(v)?v.slice(1,-1):+v;return v!==P5_OLD[k]});
const pyv=k=>{const m=py.match(new RegExp('^\\s+'+k+':\\s*\\w+\\s*=\\s*([^#\\n]+)','m'));if(!m)return undefined;const s=m[1].trim();return s==='True'?true:s==='False'?false:/^["'].*["']$/.test(s)?s.slice(1,-1):+s};
const bad=Object.keys(P5).filter(k=>k!=='duty_jit'&&pyv(k)!==undefined&&pyv(k)!==P5[k]);
chk('параметры 5C как в sim_5c.py',bad.length===0,bad.join(','));
chk('старый 5C (P5_OLD) как OLD5C в sim_5c.py',oldBad.length===0,oldBad.join(','));
// 2. центральных органов нет: заглушки бросают ошибку
const c=new Colony5C(1002,{});
for(const k of ['reg','occBins','Q','Ab']){let th=false;try{c[k][0]}catch(e){th=true}chk('заглушка '+k+' бросает ошибку',th)}
// 3. гнездо не читает память вылазки: в фазе гнезда обращение — ошибка
c.nestPhase=true;let th=false;try{c.memOwn(0)}catch(e){th=true}c.nestPhase=false;chk('память вылазки в фазе гнезда недоступна',th);
NoCameraLog.hits=0;NoLogsLog.nestHits=0;NoLogsLog.colMarks=0;
// 4. G — затухающая сумма доставленной еды; сборщики не метят зал разведки
let G=0,okG=true;const dG=Math.exp(-1/P5.tau_g);
for(let t=0;t<3000;t++){c.step();G=G*dG+c.delivered;if(Math.abs(G-c.G)>1e-6)okG=false}
chk('за 3000 тиков ни камеры, ни чтения логов гнездом',NoCameraLog.hits===0&&NoLogsLog.nestHits===0,'камера '+NoCameraLog.hits+', логи '+NoLogsLog.nestHits);
chk('сборщики не метили зал разведки',NoLogsLog.colMarks===0);
chk('запас гнезда G = затухающая сумма доставленной еды',okG);
chk('разведчики ходят, кворумы случаются, есть подтверждённые вахтёры',c.nMis>0&&c.nQuor>0&&c.nValid>0,'разведчиков '+c.nMis+', кворумов '+c.nQuor+', подтверждено '+c.nValid);
// 5. качество на 8 сидах (числа отличаются от Python из-за другого генератора; пороги мягкие)
const SEEDS=[1000,1001,1002,1003,1004,1005,1006,1007];const R={disc:[],bel:[],bel2:[],food:[],ctrl:[]};
for(const s of SEEDS){const k=new Colony5C(s,{});let first=null,ok=0,ok2=0;
 for(let t=0;t<8000;t++){if(t===4000)k.swapRoles();k.step();if(first==null&&t<4000&&k.pedalEst===k.zpl[0])first=t;if(t>=1500&&t<4000&&k.pedalEst===k.zpl[0])ok++;if(t>=5500&&k.pedalEst===k.zpl[1])ok2++}
 R.disc.push(first==null?4000:first);R.bel.push(ok/2500);R.bel2.push(ok2/2500);R.food.push(mean(k.foodHist.slice(1500,4000)));
 const q=new Colony5C(s+100,{control:true,controlRate:1.6});let fp=0;for(let t=0;t<4000;t++){q.step();if(t>=1500&&q.pedalEst>=0)fp++}R.ctrl.push(fp/2500)}
const med=a=>a.slice().sort((x,y)=>x-y)[a.length>>1];
console.log('обнаружение (медиана)',med(R.disc),'верно до',(100*mean(R.bel)).toFixed(1)+'%','после',(100*mean(R.bel2)).toFixed(1)+'%','еда',mean(R.food).toFixed(2),'ложная в контроле',(100*mean(R.ctrl)).toFixed(1)+'%');
chk('педаль находят (медиана < 3000)',med(R.disc)<3000);chk('верное убеждение после смены > 50%',mean(R.bel2)>0.5);chk('ложная педаль в контроле < 10%',mean(R.ctrl)<0.1);
// 5C.2: с выключенными исправлениями — старый 5C; со всеми включёнными — ни камеры, ни логов; каждое исправление срабатывает
const runWith=(over,seed,T,ctrl)=>{const save=Object.assign({},P5);Object.assign(P5,over);NoCameraLog.hits=0;NoLogsLog.nestHits=0;NoLogsLog.colMarks=0;
 const k=new Colony5C(seed,ctrl?{control:true,controlRate:1.5}:{});for(let t=0;t<T;t++)k.step();const r={k,cam:NoCameraLog.hits,logs:NoLogsLog.nestHits,col:NoLogsLog.colMarks};Object.assign(P5,save);return r};
{const a=runWith({hunger_explore:true,hunger_leave:true,gain_mark:true,ext_mode:'hunger',solo:true,c_solo:0,p_solo:0.3},1003,4000,false);
 chk('5C.2, все исправления: ни камеры, ни чтения логов, сборщики не метят',a.cam===0&&a.logs===0&&a.col===0);
 chk('5C.2: вылазки по голоду и основатели-одиночки случаются',a.k.nHmis>0&&a.k.nSolo>0,'по голоду '+a.k.nHmis+', одиночек '+a.k.nSolo+', ушли голодными '+a.k.nHleave);
 const b=runWith({hunger_explore:true,hunger_leave:true,gain_mark:true,solo:true},1004,3000,true);chk('5C.2, все исправления, контроль: ни камеры, ни логов',b.cam===0&&b.logs===0);
 const o=runWith(P5_OLD,1002,2000,false);chk('старый 5C: исправления не срабатывают',o.k.nHmis===0&&o.k.nSolo===0&&o.k.nHleave===0);
 let neg=false;const g=runWith({gain_mark:true,g_who:'all',g_lvl:0},1001,2500,false);for(let p=0;p<g.k.S.length;p++)if(g.k.S[p]<-1e-12)neg=true;chk('метка прироста сытости не отрицательна',!neg)}
// 6. прежние режимы не задеты: камера бит-в-бит как в эталоне
const cc=new Colony(1000,{adaptive:true,reg4c:true});for(let t=0;t<3000;t++)cc.step();
const ref=JSON.parse(fs.readFileSync(__dirname+'/ref_camera_1000.json','utf8'));
chk('камера: траектория совпадает с эталоном',JSON.stringify(cc.foodHist.slice(0,3000))===JSON.stringify(ref.food)&&cc.pedalEst===ref.pedalEst);
console.log(fail?fail+' FAIL':'все проверки прошли');process.exit(fail?1:0);
