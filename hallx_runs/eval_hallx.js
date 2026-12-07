// node eval.js <variant> <seed0> <nseeds> -> JSON по сидам
const fs=require('fs');const html=fs.readFileSync(process.env.HTML||__dirname+'/../anim/ants_arch4.html','utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,HX}=new Function(core+';return {Colony,HX};')();
if(process.argv[2]==='hallXb'){HX.tau_1=20;HX.tau_2=90}
const base={adaptive:true,reg4c:true,path:true,contrast:true,pedalDead:false,control:false};
const V={v1:{},hallX:{hallX:true},hallXb:{hallX:true},noise:{hallX:true,hxNoise:0.2},mem:{hallX:true,hxMem:50},coarse:{hallX:true,hxCoarse:25}};
const [vn,s0,ns]=[process.argv[2],+process.argv[3],+process.argv[4]];const vo=V[vn];
const mean=(a,f,t)=>{let s=0;for(let i=f;i<t;i++)s+=a[i];return s/(t-f)};
const out=[];
for(let s=s0;s<s0+ns;s++){
 const k=new Colony(s,Object.assign({},base,vo));let first=null,ok=0,ok2=0,wrong=0;
 for(let t=0;t<8000;t++){if(t===4000)k.swapRoles();k.step();
  if(first==null&&t<4000&&k.pedalEst===k.zpl[0])first=t;
  if(t>=1500&&t<4000&&k.pedalEst===k.zpl[0])ok++;if(t>=5500&&k.pedalEst===k.zpl[1])ok2++;
  const tp=k.zpl[k.pedal];if(k.pedalEst>=0&&k.pedalEst!==tp&&t>=1500&&!(t>=4000&&t<4500))wrong++}
 const q=new Colony(s+500,Object.assign({},base,vo,{control:true,controlRate:2.2}));let fp=0;
 for(let t=0;t<8000;t++){q.step();if(t>=1500&&q.pedalEst>=0)fp++}
 out.push({seed:s,disc:first==null?4000:first,bel:ok/2500,bel2:ok2/2500,food:mean(k.foodHist,1500,4000),food2:mean(k.foodHist,5500,8000),wrong:wrong/6000,ctrl:fp/6500,mis:k.nMis,marks:k.hxMarks||0});
}
console.log(JSON.stringify(out));
