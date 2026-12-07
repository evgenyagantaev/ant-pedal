// Точный репорт через зал разведки (переключатель hallX): тест ядра. node test_core_hallx.js
const fs=require('fs');const html=fs.readFileSync(__dirname+'/ants_arch4.html','utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,P,HX,hxAges,stateHash}=new Function(core+';return {Colony,P,HX,hxAges,stateHash};')();
let fail=0;const chk=(name,ok,info)=>{console.log((ok?'ok  ':'FAIL')+' '+name+(info!==undefined?'  '+info:''));if(!ok)fail++};
const mean=a=>a.reduce((p,q)=>p+q,0)/a.length;
const V1={adaptive:true,reg4c:true,path:true,contrast:true};
// 1. выключенный зал (явно false и все порчи) — бит-в-бит как без новых ключей
for(const s of [1000,1003]){const a=new Colony(s,V1),b=new Colony(s,Object.assign({},V1,{hallX:false,hxNoise:0.2,hxMem:50,hxCoarse:25}));let eq=true;
 for(let t=0;t<6000;t++){if(t===3000){a.swapRoles();b.swapRoles()}a.step();b.step();if(t%500===499&&stateHash(a)!==stateHash(b))eq=false}
 chk('зал выключен: состояние совпадает с v1, сид '+s,eq)}
// 2. без «контраст + кворум» зал не включается
chk('без контраста зал не включается',!new Colony(1000,{adaptive:true,reg4c:true,path:true,hallX:true}).hx);
// 3. оценка возрастов по двум запахам точна для сплошного отрезка визитов
const q1=Math.exp(-1/HX.tau_1),q2=Math.exp(-1/HX.tau_2);let okA=true;
for(const [a0,w] of [[26,0],[40,0],[100,20],[40,60],[250,5],[150,120]]){let n=0,m1=0,m2=0;for(let a=a0;a<=a0+w;a++){n++;m1+=q1**a;m2+=q2**a}
 const [e0,ew]=hxAges(m1/n,m2/n,q1,q2);if(Math.abs(e0-a0)>0.05||Math.abs(ew-w)>0.05)okA=false}
chk('по приросту «свежего» и «давнего» запахов отрезок визитов восстанавливается точно',okA);
// 4. таблица контраста в зале почти совпадает с таблицей v1, посчитанной в тени по тем же визитам
{const orig=Colony.prototype.hallMarkRead;let eA=0,sA=0,eF=0,sF=0;
 Colony.prototype.hallMarkRead=function(arrs,epsA,t,cs,s0){if(!this.sAb){this.sAb=new Float64Array(81);this.sFb=new Float64Array(81)}
  for(const i of arrs){const lr=this.lastRep[i];for(let j=0;j<this.H;j++){const ix=i*this.H+j,T=this.trT[ix];if(T<=lr||!this.trOut[ix]||!this.trOk[ix])continue;
   if(!(T+P.lag_b<=t-P.M_mat&&T+P.lag_a>t-P.RING+2))continue;const pl=this.trPl[ix];if(pl===this.nestPl||pl===this.ystar)continue;this.sAb[pl]+=1;this.sFb[pl]+=cs[T+P.lag_b-s0+1]-cs[T+P.lag_a-s0]}}
  return orig.call(this,arrs,epsA,t,cs,s0)};
 const c=new Colony(1001,Object.assign({},V1,{hallX:true}));
 for(let t=0;t<2400;t++){const y=c.ystar;c.step();if(c.sAb){if(c.ystar!==y){c.sAb.fill(0);c.sFb.fill(0)}for(let p=0;p<81;p++){c.sAb[p]*=c.decC;c.sFb[p]*=c.decC}
  if(t%200===0&&t>=1000)for(let p=0;p<81;p++){eA+=Math.abs(c.Ab[p]-c.sAb[p]);sA+=c.sAb[p];eF+=Math.abs(c.Fb[p]-c.sFb[p]);sF+=c.sFb[p]}}}
 Colony.prototype.hallMarkRead=orig;
 chk('таблица через зал ≈ таблица v1 (ошибка < 5%)',eA/sA<0.05&&eF/sF<0.05,'визиты '+(100*eA/sA).toFixed(2)+'%, еда '+(100*eF/sF).toFixed(2)+'%')}
// 5. качество на 8 сидах (мягкие пороги, как в test_core_con.js)
const SEEDS=[1000,1001,1002,1003,1004,1005,1006,1007];const R={disc:[],bel:[],bel2:[],food:[],ctrl:[]};
for(const s of SEEDS){const k=new Colony(s,Object.assign({},V1,{hallX:true}));let first=null,ok=0,ok2=0;
 for(let t=0;t<8000;t++){if(t===4000)k.swapRoles();k.step();if(first==null&&t<4000&&k.pedalEst===k.zpl[0])first=t;if(t>=1500&&t<4000&&k.pedalEst===k.zpl[0])ok++;if(t>=5500&&k.pedalEst===k.zpl[1])ok2++}
 R.disc.push(first==null?4000:first);R.bel.push(ok/2500);R.bel2.push(ok2/2500);R.food.push(mean(k.foodHist.slice(1500,4000)));
 const q=new Colony(s+100,Object.assign({},V1,{hallX:true,control:true,controlRate:2.2}));let fp=0;for(let t=0;t<4000;t++){q.step();if(t>=1500&&q.pedalEst>=0)fp++}R.ctrl.push(fp/2500)}
const med=a=>a.slice().sort((x,y)=>x-y)[a.length>>1];
console.log('зал: обнаружение (медиана) '+med(R.disc)+', верно до '+(100*mean(R.bel)).toFixed(1)+'%, после '+(100*mean(R.bel2)).toFixed(1)+'%, еда '+mean(R.food).toFixed(2)+', ложная в контроле '+(100*mean(R.ctrl)).toFixed(1)+'%');
chk('обнаружение до 2000 тиков (медиана)',med(R.disc)<=2000);chk('верное убеждение до смены ≥ 85%',mean(R.bel)>=0.85);chk('верное после смены ≥ 70%',mean(R.bel2)>=0.7);chk('еда ≥ 1.9',mean(R.food)>=1.9);chk('ложная педаль в контроле < 15%',mean(R.ctrl)<0.15);
// 6. прежние режимы не задеты: камера бит-в-бит как в эталоне
const cc=new Colony(1000,{adaptive:true,reg4c:true});for(let t=0;t<3000;t++)cc.step();
const ref=JSON.parse(fs.readFileSync(__dirname+'/ref_camera_1000.json','utf8'));
chk('камера: траектория совпадает с эталоном',JSON.stringify(cc.foodHist.slice(0,3000))===JSON.stringify(ref.food)&&cc.pedalEst===ref.pedalEst);
console.log(fail?'ПРОВАЛЕНО: '+fail:'все проверки пройдены');process.exit(fail?1:0);
