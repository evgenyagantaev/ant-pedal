// Проверка JS-ядра из ants_arch4.html в node (без DOM): прогон с реверсалом и контроль.
// Мир без остановок, правило подсчёта «только свободные + вахта в своём блоке», без проб и дизера; adaptive + регулятор 4c, сенсор камера (в HTML по умолчанию — память пути, её проверяет test_core_path.js). Окно K=60.
const fs=require('fs');const html=fs.readFileSync(__dirname+'/ants_arch4.html','utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,P}=new Function(core+';return {Colony,P};')();
const mean=(a,x,y)=>a.slice(x,y).reduce((p,q)=>p+q,0)/(y-x);
const t0=Date.now();
for(const seed of [1000,1001,1002,1003]){
 const c=new Colony(seed,{adaptive:true,reg4c:true});let first=-1,reAfter=-1;
 for(let t=0;t<8000;t++){if(t===4000)c.swapRoles();c.step();if(first<0&&c.pedalEst===c.zpl[0])first=t;if(t>4000&&reAfter<0&&c.pedalEst===c.zpl[1])reAfter=t-4000}
 console.log('seed',seed,'педаль найдена на тике',first,'переучилась через',reAfter,'| доля на педали до/после',mean(c.fracPedal,1500,4000).toFixed(3),mean(c.fracPedal,5500,8000).toFixed(3),'| еда/тик',mean(c.foodHist,1500,4000).toFixed(2),mean(c.foodHist,5500,8000).toFixed(2));
}
for(const seed of [2000,2001]){
 const c=new Colony(seed,{adaptive:true,reg4c:true,control:true,controlRate:2.2});let fp=0;for(let t=0;t<6000;t++){c.step();if(t>=1500&&c.pedalEst>=0)fp++}
 console.log('контроль seed',seed,'доля на педали',mean(c.fracPedal,1500,6000).toFixed(3),'еда/тик',mean(c.foodHist,1500,6000).toFixed(2),'доля времени «нашла педаль»',(fp/4500).toFixed(3));
}
console.log('время, мс',Date.now()-t0);
