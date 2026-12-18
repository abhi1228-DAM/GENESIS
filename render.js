const colors=['#ff815e','#50dfcb','#b6a0ff'],names=['Coral','Mint','Lilac'];
function arm(s,r,t,teach,id){
 let L=teach?G.teacher:G.student,home=G.ik([224,155],L),seq=r.movements.flat().map(x=>teach?x.tq:x.q),i=Math.min(5,Math.floor(t)),f=t>=6?1:t-i,k=Math.floor(i/2),pick=i%2===0,prior=i?seq[i-1]:home,a=f*f*(3-2*f),q=seq[i].map((x,j)=>x*a+prior[j]*(1-a)),[e,p]=G.fk(q,L),B=G.base;
 let out='<defs><pattern id="g'+id+'" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.1" fill="#3b4a60"/></pattern></defs><rect width="450" height="415" rx="15" fill="#101e30"/><rect width="450" height="415" fill="url(#g'+id+')"/>';
 function c([x,y],d,col,b='none',w=1){out+='<circle cx="'+x+'" cy="'+y+'" r="'+d+'" fill="'+col+'" stroke="'+b+'" stroke-width="'+w+'"/>'}
 function l([x,y],[X,Y],w,col){out+='<line x1="'+x+'" y1="'+y+'" x2="'+X+'" y2="'+Y+'" stroke="'+col+'" stroke-width="'+w+'" stroke-linecap="round"/>'}
 function txt(x,y,str,col='#aabdd1'){out+='<text x="'+x+'" y="'+y+'" font-family="DejaVu Sans" font-size="12" text-anchor="middle" fill="'+col+'">'+str+'</text>'}
 txt(98,42,'INPUT');txt(352,42,'TARGET')
 for(let j=0;j<3;j++){
 let D=s.dst[j],S=s.src[s.swap.indexOf(s.order[j])],v=s.order[j],m=r.movements[j],ok=teach||m[0].error<=10,done=t>=2*j+2;
 c(S,23,'#13253a','#394d64');c(D,25,'#101e30',colors[v],2);txt(D[0],D[1]+4,j+1,colors[v]);
 let pos=done&&ok?(teach?D:m[1].pos):ok&&t>=2*j+1?p:S;
 c(pos,16,colors[v],'#061324',3);txt(pos[0],pos[1]+4,['A','B','C'][v],'#0a1422')
 if(!teach&&done&&!r.success[j]){let z=ok?m[1].pos:m[0].pos;c(z,9,'none','#ff6565',2);txt(z[0],z[1]+4,'×','#ff6565')}
 }
 let metal=teach?'#e9e6dc':'#70dacc';
 c(B,45,'#08111c','#405168',2);c(B,37,'#29394d');
 for(let [x,y] of [[B,e],[e,p]]){l(x,y,36,'#07111d');l(x,y,29,metal);l(x,y,14,teach?'#b8bdc1':'#3cafa7');l(x,y,5,'#273c50')}
 for(let x of [B,e]){c(x,23,metal,'#0b1522',3);c(x,15,'#203247');c(x,8,'#0a1525','#68829d',2);c(x,3,'#ffbb72')}
 c(p,21,'none','#07111c',8);c(p,21,'none',metal,4);c(p,16,'none','#e5f4ff',1)
 return out
}
if(typeof module!=='undefined')module.exports=arm
