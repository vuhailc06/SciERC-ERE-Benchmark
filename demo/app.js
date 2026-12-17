"use strict";

const $ = id => document.getElementById(id);
const records = window.SCIERC;
const models = ["Traditional","PURE","PL-Marker","HGERE"];
const names = {Traditional:"MaxEnt + SVM", PURE:"PURE", "PL-Marker":"PL-Marker", HGERE:"HGERE"};
const metrics = ["NER","Rel","Rel+"];
const sym = new Set(["COMPARE","CONJUNCTION"]);
const escapeToken = {"-LRB-":"(", "-RRB-":")", "-LCB-":"{", "-RCB-":"}", "-LSB-":"[", "-RSB-":"]"};
const displayToken = word => escapeToken[word] ?? word;
const textOf = (s,span) => s.tokens.slice(span[0],span[1]+1).map(displayToken).join(" ");
const passage = tokens => tokens.map(displayToken).join(" ").replace(/\s+([.,;:!?%)\]}])/g,"$1").replace(/([([{])\s+/g,"$1");
const guard = value => String(value).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const option = (value,label,active=false) => `<option value="${guard(value)}"${active ? " selected":""}>${guard(label)}</option>`;
const same = (a,b) => a[0]===b[0] && a[1]===b[1];
const order = (a,b) => a[0]-b[0] || a[1]-b[1] || String(a[2]??"").localeCompare(String(b[2]??""));
const selectedSeed = {Traditional:42,PURE:0,"PL-Marker":42,HGERE:42};
let pos=0, model="HGERE", view="pred", metric="Rel+", subject=0, object=1, factor="ter", allowed=[];
const current=()=>records[pos];
const dataFor=(method=model,seed=selectedSeed[method])=>current().runs[method][seed];
const boundaries = span => `${span[0]}–${span[1]}`;
const spanTxt = (s,span) => `${textOf(s,span)} [${boundaries(span)}]`;
const mark = (s,span,strict=false) => `<span class="word">${guard(textOf(s,span))}</span><span class="sub">${guard(boundaries(span))}${strict ? " · "+guard(span[2]??"∅"):""}</span>`;
const uniqueSpans = spans => [...new Map(spans.map(a=>[`${a[0]},${a[1]}`,a])).values()].sort(order);
const countSpans = (n,L) => {const k=Math.min(n,L); return k*n - k*(k-1)/2;};

function eventMap(data,kind) {
  const [entities,relations]=data, out=new Map();
  if(kind==="NER"){
    for(const ent of entities) out.set(JSON.stringify(ent),ent);
  }else{
    const types = new Map(entities.map(e=>[`${e[0]},${e[1]}`,e[2]]));
    for(const [a,b,c,d,rel] of relations){
      let u=[a,b],v=[c,d];
      if(kind==="Rel+"){u.push(types.get(`${a},${b}`)??"__MISSING__");v.push(types.get(`${c},${d}`)??"__MISSING__");}
      if(sym.has(rel)&&order(u,v)>0) [u,v]=[v,u];
      const ev=[u,v,rel];out.set(JSON.stringify(ev),ev);
    }
  }
  return out;
}

function compareEvents(ref,pred){
  const good=[...ref.keys()].filter(k=>pred.has(k)).length;
  return [good,ref.size-good,pred.size-good];
}
function table(headers,rows,empty="Câu này không có sự kiện ở thiết lập đã chọn.") {
  return rows.length ? `<div class="scrollTable"><table><thead><tr>${headers.map(h=>`<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows.map(cols=>`<tr>${cols.map(c=>`<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : `<p class="blank">${guard(empty)}</p>`;
}
function pills(items,attr,active) {
  return `<div class="pills">${items.map(x=>`<button data-${attr}="${guard(x)}" aria-pressed="${x===active}">${guard(x)}</button>`).join("")}</div>`;
}
function eventCells(event,kind) {
  const s=current();
  if(kind==="NER") return [mark(s,event),guard(event[2])];
  const [u,v,label]=event;
  return [mark(s,u,kind==="Rel+"),`${guard(label)} <span class="arrow">${sym.has(label)?"↔":"→"}</span>`,mark(s,v,kind==="Rel+")];
}
function eventHeader(kind) {return kind==="NER" ? ["Span","Loại thực thể"] : ["Đầu mút A","Quan hệ","Đầu mút B"];}
function countsPills([tp,fn,fp]){return `<div class="score"><span class="chip correct">Đúng ${tp}</span><span class="chip miss">Thiếu ${fn}</span><span class="chip extra">Thừa ${fp}</span></div>`;}
function stability(method) {
  const freq=new Map();
  for(const d of Object.values(current().runs[method])) for(const id of eventMap(d,metric).keys()) freq.set(id,(freq.get(id)??0)+1);
  return freq;
}
function sortedIds(groups) {
  const ids=new Set(groups.flatMap(x=>[...x.keys()]));
  return [...ids].sort((a,b)=>{
    const x=JSON.parse(a),y=JSON.parse(b);
    return (metric==="NER"?order(x,y):order(x[0],y[0]) || order(x[1],y[1])) || a.localeCompare(b);
  });
}
function metricCaption(){
  return metric==="NER"?"Khớp hai biên và loại thực thể.":metric==="Rel"?"Khớp hai đầu mút, hướng và nhãn quan hệ. COMPARE và CONJUNCTION được tính một lần ở cả hai hướng.":"Khớp Rel và loại thực thể của cả hai đầu mút. COMPARE và CONJUNCTION được tính một lần ở cả hai hướng.";
}
function predictionPanel(){
  const ref=eventMap(current().gold,metric), pred=eventMap(dataFor(),metric), freq=stability(model);
  const rows=sortedIds([ref,pred]).map(k=>{
    const hit=ref.has(k)&&pred.has(k);
    const status=hit?["correct","Đúng"]:ref.has(k)?["miss","Thiếu"]:["extra","Thừa"];
    return [...eventCells(JSON.parse(k),metric),`<span class="chip ${status[0]}">${status[1]}</span>`,`${freq.get(k)??0}/5`];
  });
  return `<section><div class="sectionHeading"><div><h2>Nhãn chuẩn và dự đoán</h2><p>${metricCaption()}</p></div>${pills(metrics,"metric",metric)}</div>${countsPills(compareEvents(ref,pred))}
  ${table([...eventHeader(metric),"So với gold","Seed có dự đoán"],rows)}
  <p class="hint">Chỉ số token bắt đầu từ 0 trong câu và bao gồm cả hai biên. Cột cuối đếm số lần đúng cùng một sự kiện dự đoán ở năm lần chạy của ${names[model]}.</p></section>`;
}
function comparisonPanel(){
  const ref=eventMap(current().gold,metric);
  const chosen=models.map(m=>eventMap(dataFor(m),metric)), freq=models.map(stability);
  const selectors=models.map(m=>`<label><span class="methodTitle">${names[m]}</span><select aria-label="Seed ${names[m]}" data-compseed="${m}">${seedOptions(m)}</select></label>`).join("");
  const totals=chosen.map(p=>compareEvents(ref,p));
  const rows=sortedIds([ref,...freq]).map(k=>[...eventCells(JSON.parse(k),metric),ref.has(k)?"Có":"—",...models.map((m,i)=>{
    const p=chosen[i].has(k),g=ref.has(k),cl=p?(g?"correct":"extra"):(g?"miss":"");
    return `<span class="chip ${cl}">${p?"Có":"—"}</span> <span>${freq[i].get(k)??0}/5</span>`;
  })]);
  return `<section><div class="sectionHeading"><div><h2>Bốn phương pháp trên cùng câu</h2><p>${metricCaption()}</p></div>${pills(metrics,"metric",metric)}</div><div class="compCards">${selectors}</div>
  ${table(["Phương pháp","Seed","Đúng","Thiếu","Thừa"],models.map((m,i)=>[names[m],selectedSeed[m],...totals[i]]))}
  <h3>Độ ổn định theo sự kiện</h3><p class="hint">Mỗi ô cho biết sự kiện có xuất hiện ở seed đang chọn và có mặt trong bao nhiêu lần chạy. Bảng gồm cả sự kiện chỉ xuất hiện ở một seed khác.</p>
  ${table([...eventHeader(metric),"Gold",...models.map(m=>names[m])],rows)}</section>`;
}
function seedOptions(m){return Object.keys(current().runs[m]).map(n=>option(n,`Seed ${n}`,Number(n)===selectedSeed[m])).join("");}
function applyFilters(){
  const q=$("search").value.trim().toLocaleLowerCase(),doc=$("document").value;
  allowed=records.flatMap((s,i)=>(!doc || s.document===doc) && (!q || `${s.document} ${passage(s.tokens)}`.toLowerCase().includes(q)) ? [i] : []);
  if(!allowed.includes(pos) && allowed.length){pos=allowed[0];resetPair();}
  render();
}
function list(){
  $("sentences").innerHTML=allowed.map(i=>{const s=records[i];return `<button data-pos="${i}" class="${i===pos?"active":""}" aria-current="${i===pos}"><small>${guard(s.document)} · Câu ${s.number}</small><span class="excerpt" lang="en">${guard(passage(s.tokens))}</span></button>`;}).join("") || '<p class="blank">Không có câu phù hợp.</p>';
  $("found").textContent=allowed.length;
}
function resetPair(){
  subject=0;object=1;
  const spans=inspectedSpans(), relation=dataFor()[1][0];
  if (relation) {
    const a=spans.findIndex(s=>same(s,relation)),b=spans.findIndex(s=>same(s,relation.slice(2,4)));
    if (a>=0 && b>=0 && a!==b) {subject=a;object=b;}
  }
}
function render(){
  list();const s=current();
  const empty=allowed.length===0;
  $("workspace").hidden=empty;
  if(empty)return;
  $("location").textContent=`${s.document}  /  Câu ${s.number}  ·  ${s.tokens.length} token`;
  $("quotation").textContent=passage(s.tokens);
  $("context").innerHTML=records.filter(r=>r.document===s.document).map(r=>`<p class="contextRow ${r===s?"active":""}"><strong>Câu ${r.number}.</strong> ${guard(passage(r.tokens))}</p>`).join("");
  const idx=allowed.indexOf(pos);$("prev").disabled=idx<=0;$("next").disabled=idx+1>=allowed.length;
  $("model").value=model;$("seed").innerHTML=seedOptions(model);
  for(const b of document.querySelectorAll("[data-view]")) b.setAttribute("aria-pressed",b.dataset.view===view);
  renderPanel();
}
function renderPanel(){$("panel").innerHTML=view==="pred"?predictionPanel():view==="compare"?comparisonPanel():mechanismPanel();}
function choose(i){if(i===undefined)return;pos=i;resetPair();render();$("sentences").querySelector(".active")?.scrollIntoView({block:"nearest",inline:"nearest"});}
function inspectedSpans(){
  return uniqueSpans(model==="HGERE"?current().retained:dataFor()[0]);
}
function cell(n,label){return `<div class="cell"><strong>${n}</strong><span>${label}</span></div>`;}
function box(title,source,body){return `<div class="box"><div class="sectionHeading"><h3>${title}</h3><span class="tag">${source}</span></div>${body}</div>`;}
function selectSpanOptions(spans,index,skip=-1){
  return spans.map((s,i)=>i===skip?"":option(i,spanTxt(current(),s)+(s[2]?` · ${s[2]}`:""),i===index)).join("");
}
function picker(spans) {
  if(!spans.length)return `<p class="hint">Câu này không có span được giữ lại ở đầu vào RE.</p>`;
  const label=model==="HGERE"?"Ứng viên":model==="Traditional"?"Thực thể":"Vai";
  return `<div class="picker"><label>${label} A<select id="subject">${selectSpanOptions(spans,subject)}</select></label>${spans.length>1?`<label>${label} B<select id="object">${selectSpanOptions(spans,object,subject)}</select></label>`:""}</div>`;
}
function features(items) {
  return `<div class="features">${items.map(([k,v])=>`<div class="feat"><code>${guard(k)}</code><span>${guard(v)}</span></div>`).join("")}</div>`;
}
function markedText(a,b,typed){
  const tokens=current().tokens, spans=[[a,typed?`SUBJ:${a[2]}`:"SUBJ"]];
  if(b) spans.push([b,`OBJ:${b[2]}`]);
  return `<div class="sequence" lang="en">${tokens.map((t,i)=>[
    ...spans.filter(([s])=>s[0]===i).map(([,l])=>`<span class="slot">⟨${guard(l)}⟩</span>`),
    guard(displayToken(t)),
    ...spans.filter(([s])=>s[1]===i).map(([,l])=>`<span class="slot">⟨/${guard(l)}⟩</span>`)
  ].join(" ")).join(" ")}</div>`;
}
function savedPair(a,b) {
  if(!a || !b)return "";
  const s=current(),matching=dataFor()[1].filter(r=>same(a,r)&&same(b,r.slice(2,4)) || same(b,r)&&same(a,r.slice(2,4)));
  const detail=matching.length?matching.map(r=>`<p><b>${guard(textOf(s,r))}</b> ${sym.has(r[4])?"↔":"→"} <b>${guard(textOf(s,r.slice(2,4)))}</b> · ${guard(r[4])}</p>`).join(""):"<p>Tệp kết quả không ghi nhận quan hệ dương cho hai span này.</p>";
  return box("Kết quả cho cặp đang chọn","Dự đoán đã lưu",detail);
}
function traditionalDetail(a,b){
  const s=current(),w=s.tokens, normal=t=>displayToken(t).toLowerCase();
  const how=box("Span → MaxEnt → thực thể","Nguyên lý","<p>MaxEnt kết hợp đặc trưng từ vựng, hình dạng và ngữ cảnh. Bộ giải mã giữ span khi xác suất lớn nhất trong các lớp thực thể đạt ngưỡng 0,65.</p>");
  if(!a)return how;
  const f=[["phrase",w.slice(a[0],a[1]+1).map(normal).join(" ")],["width",a[1]-a[0]+1],["left1",a[0]?normal(w[a[0]-1]):"<BOS>"],["right1",a[1]+1<w.length?normal(w[a[1]+1]):"<EOS>"]];
  const e=box("Đặc trưng NER của span A","Tính lại từ token",features(f));
  if(!b)return how+e;
  const [x,y]=[a,b].sort(order), gap=y[0]-x[1]-1,mid=w.slice(x[1]+1,y[0]).map(normal);
  const fs=[["type_pair",x[2]+"|"+y[2]],["distance",gap<=10?Math.max(0,gap):gap<=20?"11-20":">20"],["between_first",mid[0]??"<EMPTY>"],["between_last",mid[mid.length-1]??"<EMPTY>"]];
  return how+e+box("Cặp thực thể → Linear SVM","Tính lại đặc trưng RE",`<p>Hai thực thể được xếp theo vị trí. SVM xét cặp một lần và dùng nhãn có hướng để giải mã chiều quan hệ. Dưới đây là bốn đặc trưng của cặp đã chọn.</p>${features(fs)}`);
}
function pureDetail(a,b){
  let desc=box("Biên trái + biên phải + độ dài → loại thực thể","Nguyên lý","<p>PURE liệt kê các span dài tối đa 8 token. Bộ phân loại NER dùng biểu diễn hai biên từ SciBERT và embedding độ dài. Bộ RE nhận các thực thể được NER giữ lại.</p>");
  if(a&&b)desc+=box("Mã hóa riêng cho một cặp có thứ tự","Tái dựng trên token của câu",`<p>A đóng vai subject, B đóng vai object. Hai cặp solid marker mang loại thực thể, được chèn trực tiếp vào văn bản. Ký hiệu dưới đây chỉ vị trí và loại marker trên token của câu; đầu vào encoder còn có WordPiece và ngữ cảnh.</p>${markedText(a,b,true)}<p>Classifier dùng hai hidden state ở marker mở của subject và object để dự đoán quan hệ.</p>`);
  return desc;
}
function plDetail(spans,a,b){
  const limit=8, tokens=current().tokens.length, last=Math.min(tokens-1,limit-1);
  let body=box("Đóng gói span cho NER","Minh họa theo biên token",`<p>Mỗi ứng viên có hai levitated marker mang vị trí hai biên. Mô hình gom các span lân cận theo thứ tự biên. Ví dụ ứng viên bắt đầu ở token 0 có biên phải từ 0 đến ${last}. Bộ phân loại NER đọc cả hai marker và hai token biên.</p>`);
  if(!a)return body;
  const examples=spans.filter(x=>!same(a,x)).slice(0,4);
  if(b&&!examples.some(x=>same(x,b))){examples.pop();examples.push(b);}
  body+=box("Một subject, nhiều object","Minh họa cấu trúc packing",`<p>Subject A nằm trong văn bản giữa hai solid marker. Các object được gắn cặp levitated marker ở vùng riêng, với vị trí neo tại hai biên. Một nhóm RE có tối đa 16 object. Hình rút gọn tối đa bốn object khác subject để đọc trên màn hình.</p>${markedText(a,null,false)}
  <div class="chips">${examples.map(x=>`<span class="chip">O ${guard(textOf(current(),x))} · neo ${boundaries(x)}</span>`).join("")}</div>
  <p>Object marker đọc văn bản và marker cùng cặp. Văn bản đọc văn bản. Mask chặn việc một cặp levitated marker đọc trực tiếp các cặp khác.</p>`);
  return body+box("Ghép điểm hai hướng","Nguyên lý","<p>Với cặp A, B, mô hình đổi nhãn của lượt B→A về chiều A→B rồi cộng hai vector log-xác suất để chọn nhãn. COMPARE và CONJUNCTION giữ cùng nhãn khi đổi chiều.</p>");
}
function hgDetail(spans,a,b){
  const s=current();
  let body=box("Span pruner của nhóm · seed 46","Ứng viên đã lưu",`<p>Pruner sinh ${countSpans(s.tokens.length,12)} span khả dĩ theo giới hạn 12 token trong câu. Tệp trước lọc chồng lấn chứa ${s.before_filter} ứng viên. Tệp đầu vào mô hình joint còn <b>${spans.length}</b>.</p><details><summary>Xem các span sau lọc</summary><div class="chips">${spans.map(x=>`<span class="chip">${guard(spanTxt(s,x))}</span>`).join("")}</div></details>`);
  if(a&&b){
    const third=spans.find(x=>!same(x,a)&&!same(x,b));
    const picked=factor==="ter" || third?factor:"ter";
    const nodes=picked==="ter"?["s(A)","o(B)","r(A,B)"]:picked==="sib"?["r(A,B)","r(A,C)"]:["r(A,B)","r(C,B)"];
    const meaning={ter:"Ter liên kết vai subject của A, vai object của B và nút quan hệ r(A,B).",sib:"Sibling nối hai nút quan hệ chung subject A.",cop:"Co-parent nối hai nút quan hệ chung object B."};
    body+=box("Bên trong hypergraph","Tái dựng một phần cấu trúc",`<p>Với mỗi cặp ứng viên phân biệt, r(A,B) là nút biểu diễn quan hệ còn phải phân loại. Các cặp cuối cùng nhận NIL cũng tham gia không gian ứng viên.</p>
    ${pills(third?["ter","sib","cop"]:["ter"],"factor",picked)}
    <div class="graph"><div class="diagram"><span class="node factor">factor ${picked}</span><span class="jointArrow">⟷</span>${nodes.map(n=>`<span class="node">${n}</span>`).join("")}</div></div><p>${meaning[picked]}${picked!=="ter"?` C là “${guard(textOf(s,third))}” [${boundaries(third)}].`:""}</p>`);
  }
  return body+box("Ba vòng truyền thông điệp → nhãn cuối","Minh họa nguyên lý","<p>Mỗi vòng tổng hợp thông điệp theo các kết nối ter, sib, cop và cập nhật biểu diễn. Hai bộ phân loại đọc biểu diễn cuối để gán loại thực thể và quan hệ. Dữ liệu đã lưu cho biết kết quả sau vòng cuối; mức chú ý, vector và nhãn theo từng vòng không có trong output.</p>");
}
function mechanismPanel(){
  const s=current(),spans=inspectedSpans(),a=spans[subject],b=spans[object], k=spans.length;
  const maxLen=model==="Traditional"?13:model==="HGERE"?12:8;
  const pairs=k*(k-1)/(model==="Traditional"?2:1);
  const label1=model==="HGERE"?"span pruner giữ":"thực thể NER giữ";
  const explanation=model==="Traditional"?"cặp theo vị trí": "cặp có thứ tự, A ≠ B";
  return `<section><div class="sectionHeading"><div><h2>${names[model]} qua từng bước</h2><p>${s.document} · Câu ${s.number} · Seed ${selectedSeed[model]}</p></div></div>
  <div class="flow">${cell(countSpans(s.tokens.length,maxLen),`span dài ≤ ${maxLen} token`)}${cell(k,label1)}${cell(pairs,explanation)}${cell(eventMap(dataFor(),"Rel").size,"quan hệ dương đã lưu")}</div>
  <p class="hint">Số cặp được tính từ các span phân biệt trong câu. Số lượt encoder còn phụ thuộc cách đóng gói đầu vào.</p>
  ${picker(spans)}${model==="Traditional"?traditionalDetail(a,b):model==="PURE"?pureDetail(a,b):model==="PL-Marker"?plDetail(spans,a,b):hgDetail(spans,a,b)}${savedPair(a,b)}</section>`;
}
function handlePanelClick(e){
  const btn=e.target.closest("button");
  if(!btn)return;
  if(btn.dataset.metric){metric=btn.dataset.metric;renderPanel();}
  if(btn.dataset.factor){factor=btn.dataset.factor;renderPanel();}
}
function handlePanelChange(e){
  const el=e.target;
  if(el.dataset.compseed){selectedSeed[el.dataset.compseed]=Number(el.value);resetPair();render();}
  else if(el.id==="subject"){subject=Number(el.value);if(object===subject)object=inspectedSpans().findIndex((_,i)=>i!==subject);renderPanel();}
  else if(el.id==="object"){object=Number(el.value);renderPanel();}
}
function start(){
  if(!Array.isArray(records)||records.length===0){
    $("workspace").textContent="Thiếu gói dự đoán. Hãy đặt data.js cạnh index.html hoặc chạy lại scripts/build_demo.py.";return;
  }
  const docs=[...new Set(records.map(s=>s.document))];
  $("inventory").textContent=`${docs.length} tài liệu · ${records.length} câu`;
  $("document").innerHTML=option("","Tất cả tài liệu")+docs.map(d=>option(d,d)).join("");
  $("model").innerHTML=models.map(m=>option(m,names[m])).join("");
  $("document").addEventListener("change",applyFilters);$("search").addEventListener("input",applyFilters);
  $("sentences").addEventListener("click",e=>{const b=e.target.closest("button");if(b)choose(Number(b.dataset.pos));});
  $("prev").addEventListener("click",()=>choose(allowed[allowed.indexOf(pos)-1]));
  $("next").addEventListener("click",()=>choose(allowed[allowed.indexOf(pos)+1]));
  $("model").addEventListener("change",e=>{model=e.target.value;resetPair();render();});
  $("seed").addEventListener("change",e=>{selectedSeed[model]=Number(e.target.value);resetPair();render();});
  document.querySelector(".tabs").addEventListener("click",e=>{const b=e.target.closest("button");if(b){view=b.dataset.view;render();}});
  $("panel").addEventListener("click",handlePanelClick);$("panel").addEventListener("change",handlePanelChange);
  resetPair();applyFilters();
}
start();
