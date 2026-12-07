// Тень v1: в режиме зала параллельно считаем таблицу v1 по тем же визитам и сравниваем
const fs=require('fs');const html=fs.readFileSync(__dirname+'/../anim/ants_arch4.html','utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,P}=new Function(core+';return {Colony,P};')();
const NP=81;const base={adaptive:true,reg4c:true,path:true,contrast:true,hallX:true};
const extra=JSON.parse(process.argv[2]||'{}');
const orig=Colony.prototype.hallMarkRead;
Colony.prototype.hallMarkRead=function(arrs,epsA,t,cs,s0){
 if(!this.sAb){this.sAb=new Float64Array(NP);this.sFb=new Float64Array(NP)}
 const H=this.H;
 for(let q=0;q<arrs.length;q++){const i=arrs[q],eps=epsA[q],lr=this.lastRep[i];
  for(let j=0;j<H;j++){const ix=i*H+j,T=this.trT[ix];if(T<=lr||!this.trOut[ix]||!this.trOk[ix])continue;
   const tv=Math.max(t-Math.round((t-T)*(1+eps)),0);if(!(tv+P.lag_b<=t-P.M_mat&&tv+P.lag_a>t-P.RING+2))continue;
   const pl=this.trPl[ix];if(pl===this.nestPl||pl===this.ystar)continue;const w=cs[tv+P.lag_b-s0+1]-cs[tv+P.lag_a-s0];this.sAb[pl]+=1;this.sFb[pl]+=w}}
 return orig.call(this,arrs,epsA,t,cs,s0)};
const oq=Colony.prototype.quorumStep;
Colony.prototype.quorumStep=function(t,nbq){if(this.sAb){const d=this.decC;for(let p=0;p<NP;p++){this.sAb[p]*=d;this.sFb[p]*=d}}return oq.call(this,t,nbq)};
// при смене кормушки v1 обнуляет Ab/Fb — то же для тени
const ob=Colony.prototype.brainCon;
Colony.prototype.brainCon=function(t){const y=this.ystar;const r=ob.call(this,t);if(this.sAb&&this.ystar!==y){this.sAb.fill(0);this.sFb.fill(0)}return r};
let eA=0,sA=0,eF=0,sF=0,nCmp=0;const G={near:[0,0,0,0],far:[0,0,0,0]};const nb=p=>{const r=Math.floor(p/9),c=p%9;return Math.max(Math.abs(r-4),Math.abs(c-4))<=1};
for(let s=8000;s<8016;s++){const c=new Colony(s,Object.assign({},base,extra));
 for(let t=0;t<4000;t++){c.step();if(t%250===0&&t>=1000&&c.sAb){for(let p=0;p<NP;p++){const g=G[nb(p)?"near":"far"];g[0]+=Math.abs(c.Ab[p]-c.sAb[p]);g[1]+=c.sAb[p];g[2]+=Math.abs(c.Fb[p]-c.sFb[p]);g[3]+=c.sFb[p];eA+=Math.abs(c.Ab[p]-c.sAb[p]);sA+=c.sAb[p];eF+=Math.abs(c.Fb[p]-c.sFb[p]);sF+=c.sFb[p]}nCmp++}}}
console.log(JSON.stringify(extra),'отн. ошибка «визиты» '+(100*eA/sA).toFixed(2)+'%, «еда после визита» '+(100*eF/sF).toFixed(2)+'%, сравнений '+nCmp);
for(const k in G)console.log(k,"визиты",(100*G[k][0]/G[k][1]).toFixed(2)+"%","еда",(100*G[k][2]/G[k][3]).toFixed(2)+"%","доля визитов",(G[k][1]/sA).toFixed(2))
