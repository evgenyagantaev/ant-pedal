// Регулятор 4c против обычного (без упреждения) в мире без остановок, правило подсчёта одно: 8 сидов, T=4000
const fs=require('fs');const html=fs.readFileSync(__dirname+'/ants_arch4.html','utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,P}=new Function(core+';return {Colony,P};')();
const mean=a=>a.reduce((p,q)=>p+q,0)/a.length;
const med=a=>{const g=a.filter(x=>x!=null).sort((p,q)=>p-q);return g.length?g[Math.floor(g.length/2)]:null};
function peak(x){const n=x.length,m=mean(x),y=x.map((v,i)=>(v-m)*(0.5-0.5*Math.cos(2*Math.PI*i/(n-1))));let best=0;
 for(let per=100;per<=300;per+=2){const w=2*Math.PI/per;let re=0,im=0;for(let i=0;i<n;i++){re+=y[i]*Math.cos(w*i);im+=y[i]*Math.sin(w*i)}best=Math.max(best,4*Math.hypot(re,im)/n)}return best}
const SEEDS=[1000,1001,1002,1003,1004,1005,1006,1007];
const CF={'обычный регулятор':{reg4c:false},'регулятор 4c':{reg4c:true}};
for(const [name,o] of Object.entries(CF)){
 const R={disc:[],bel:[],food:[],cv:[],pk:[],ctrl:[]};
 for(const s of SEEDS){
  const c=new Colony(s,Object.assign({adaptive:true},o));let first=null,ok=0;
  for(let t=0;t<4000;t++){c.step();if(first==null&&c.pedalEst===c.zpl[0])first=t;if(t>=1500&&c.pedalEst===c.zpl[0])ok++}
  const fp=c.fracPedal.slice(1500,4000),m=mean(fp);
  R.disc.push(first);R.bel.push(ok/2500);R.food.push(mean(c.foodHist.slice(1500,4000)));R.pk.push(peak(fp));
  const sm=[];for(let i=50;i<fp.length;i++)sm.push(mean(fp.slice(i-50,i)));R.cv.push(Math.sqrt(mean(sm.map(v=>(v-mean(sm))**2)))/mean(sm));
  const cc=new Colony(s+100,Object.assign({adaptive:true,control:true,controlRate:2.2},o));let fpos=0;for(let t=0;t<4000;t++){cc.step();if(t>=1500&&cc.pedalEst>=0)fpos++}R.ctrl.push(fpos/2500);
 }
 console.log(name,JSON.stringify({disc:med(R.disc),belief:+mean(R.bel).toFixed(2),food:+mean(R.food).toFixed(2),cv:+mean(R.cv).toFixed(2),peak:+mean(R.pk).toFixed(3),ctrlFalse:+mean(R.ctrl).toFixed(3)}));
}
