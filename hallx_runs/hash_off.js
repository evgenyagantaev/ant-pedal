// node hash.js <html> -> печатает хеши состояния по сидам
const fs=require('fs');const html=fs.readFileSync(process.argv[2],'utf8');
const core=html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const {Colony,stateHash}=new Function(core+';return {Colony,stateHash};')();
const opts={control:false,adaptive:true,pedalDead:false,reg4c:true,path:true,contrast:true};
const out=[];for(const s of [8000,8001,8002,8003,8004,555,123456]){const c=new Colony(s,Object.assign({},opts));for(let t=0;t<20000;t++){if(t===8000)c.swapRoles();c.step();if((t+1)%2000===0)out.push(s+':'+(t+1)+':'+stateHash(c))}}
// контроль
{const c=new Colony(9100,Object.assign({},opts,{control:true}));for(let t=0;t<6000;t++)c.step();out.push('ctrl:'+stateHash(c))}
console.log(out.join('\n'));
