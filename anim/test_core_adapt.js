// Проверка адаптивного убеждения (АРХ 4b: гистерезис и сюрприз, без проб и дизера) в JS-ядре: adaptive=false/true на 8 сидах (swap, мёртвая педаль, контроль)
const fs=require('fs');const html=fs.readFileSync(__dirname+'/ants_arch4.html','utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,P}=new Function(core+';return {Colony,P};')();
const mean=(a,x,y)=>a.slice(x,y).reduce((p,q)=>p+q,0)/(y-x);
const med=a=>{const g=a.filter(x=>x!=null).sort((p,q)=>p-q);return g.length?g[Math.floor(g.length/2)]:null};
const SEEDS=[1000,1001,1002,1003,1004,1005,1006,1007];
for(const adaptive of [false,true]){
 const R={fp:[],fo:[],bel:[],disc:[],rel:[],dead:[],ctrlFP:[],nSurPre:0,nSurCtrl:0};
 for(const s of SEEDS){
  const c=new Colony(s,{adaptive,reg4c:true});let first=null,re=null,ok=0;
  for(let t=0;t<8000;t++){if(t===4000)c.swapRoles();c.step();if(first==null&&c.pedalEst===c.zpl[0])first=t;if(t>4000&&re==null&&c.pedalEst===c.zpl[1])re=t-4000;
   if(t>=1500&&t<4000&&c.pedalEst===c.zpl[0])ok++}
  R.fp.push(mean(c.fracPedal,1500,4000));R.fo.push(mean(c.foodHist,1500,4000));R.bel.push(ok/2500);R.disc.push(first);R.rel.push(re);
  R.nSurPre+=c.events.filter(e=>e[1]==='surprise'&&e[0]<4000).length;
  const d=new Colony(s,{adaptive,reg4c:true});let notice=null;
  for(let t=0;t<6000;t++){if(t===4000)d.opts.pedalDead=true;d.step();if(t>4000&&notice==null&&d.pedalEst!==d.zpl[0]){notice=t-4000}}
  R.dead.push(notice);
  const k=new Colony(s+500,{adaptive,reg4c:true,control:true,controlRate:2.3});let fpc=0;for(let t=0;t<6000;t++){k.step();if(t>=1500&&k.pedalEst>=0)fpc++}
  R.ctrlFP.push(fpc/4500);R.nSurCtrl+=k.events.filter(e=>e[1]==='surprise').length;
 }
 const m=a=>(a.reduce((p,q)=>p+q,0)/a.length);
 console.log('adaptive='+adaptive,'| доля на педали до',m(R.fp).toFixed(3),'| еды/тик',m(R.fo).toFixed(2),'| убеждение верно',(m(R.bel)*100).toFixed(0)+'%','| открытие (медиана)',med(R.disc),'| переобучение',med(R.rel),'| мёртвая педаль: заметила через',med(R.dead),'(не заметила: '+R.dead.filter(x=>x==null).length+')','| ложная педаль в контроле',(m(R.ctrlFP)*100).toFixed(1)+'%','| сюрпризов до 4000:',R.nSurPre,'в контроле:',R.nSurCtrl);
}
