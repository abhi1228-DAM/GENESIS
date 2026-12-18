const vm=require('vm'),assert=require('assert');
let nodes={},context={document:{getElementById:id=>nodes[id]??={value:({mode:'learn',order:'201',env:'0',n:'6'})[id]}},cancelAnimationFrame:()=>{},requestAnimationFrame:f=>context.frame=f,performance:{now:()=>0}}
vm.runInNewContext(require('fs').readFileSync('GENESIS.html','utf8').split('<script>')[1].split('</script>')[0],context)
for(let env of ['0','1','2'])for(let order of ['201','012','021','102','120','210'])for(let mode of ['copy','geo','bias','learn','fixed','active']){
 nodes.env.value=env;nodes.order.value=order;nodes.mode.value=mode;nodes.mode.onchange();nodes.go.onclick();context.frame(3300);context.frame(7000);assert(nodes.status.textContent.includes('Finished'));assert(!nodes.b.innerHTML.includes('NaN'))}
nodes.run.onclick();assert(nodes.report.innerHTML.includes('25/200'));console.log('108 control paths passed using mock DOM')
