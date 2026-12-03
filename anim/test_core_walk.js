// Мир без остановок (единственный оставшийся): 8 сидов, реверсал на 4000; контроль; никто не стоит; проб нет
const fs=require('fs');const html=fs.readFileSync(__dirname+'/ants_arch4.html','utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,P}=new Function(core+';return {Colony,P};')();
const mean=(a,x,y)=>a.slice(x,y).reduce((p,q)=>p+q,0)/(y-x);
const med=a=>{const g=a.filter(x=>x!=null).sort((p,q)=>p-q);return g.length?g[Math.floor(g.length/2)]:null};
const SEEDS=[1000,1001,1002,1003,1004,1005,1006,1007];
const R={fp:[],fo:[],bel:[],disc:[],rel:[],ctrl:[],stand:0,probes:0};
for(const s of SEEDS){
 const c=new Colony(s,{adaptive:true,reg4c:true});let first=null,re=null,ok=0;
 for(let t=0;t<8000;t++){if(t===4000)c.swapRoles();c.step();if(first==null&&c.pedalEst===c.zpl[0])first=t;if(t>4000&&re==null&&c.pedalEst===c.zpl[1])re=t-4000;if(t>=1500&&t<4000&&c.pedalEst===c.zpl[0])ok++;
  for(let i=0;i<100;i++){if(c.state[i]===2)R.stand++;if(c.kind[i]===3)R.probes++}}
 R.fp.push(mean(c.fracPedal,1500,4000));R.fo.push(mean(c.foodHist,1500,4000));R.bel.push(ok/2500);R.disc.push(first);R.rel.push(re);
 const cc=new Colony(s+100,{adaptive:true,reg4c:true,control:true,controlRate:2.2});let fpos=0;for(let t=0;t<5000;t++){cc.step();if(t>=1500&&cc.pedalEst>=0)fpos++}R.ctrl.push(fpos/3500);
}
console.log('walk',JSON.stringify({frac:+(mean(R.fp,0,8)).toFixed(3),food:+mean(R.fo,0,8).toFixed(2),belief:+mean(R.bel,0,8).toFixed(2),discMed:med(R.disc),relearnMed:med(R.rel),relearnN:R.rel.filter(x=>x!=null).length,ctrlFalse:+mean(R.ctrl,0,8).toFixed(3),standing:R.stand,probes:R.probes}));
if(R.stand) console.error('FAIL: есть стоящие (состояние 2):',R.stand);
if(R.probes) console.error('FAIL: есть пробы (kind 3):',R.probes);
