from pathlib import Path
import json,statistics,html,base64,csv,datetime,collections,re,hashlib
Q=Path(__file__).resolve().parents[1]
manifest=json.loads((Q/'manifest.json').read_text());samples=manifest['samples'];lookup={s['id']:s for s in samples}
NAMES={'tesseract_raw':'Tesseract 原图','tesseract_up4':'Tesseract 放大4倍','ppocr_paced_raw':'PP-OCRv5 mobile 原图','ppocr_paced_up4':'PP-OCRv5 mobile 放大4倍','ddddocr_default':'ddddocr 默认模型','ddddocr_beta':'ddddocr beta模型','muggle_ocr_cpu':'Muggle 普通OCR','muggle_captcha_cpu':'Muggle Captcha','fpyzm_legacy':'历史 fpyzm 专用模型','glm_up4':'GLM-OCR 放大4倍','paddlevl_up4':'PaddleOCR-VL 放大4倍'}
MAIN=list(NAMES);allrows=[];byengine={};summary={};resources=[]
for p in sorted((Q/'responses').glob('*/records.jsonl')):
 rows=[json.loads(x) for x in p.read_text().splitlines()];byengine[p.parent.name]=rows;allrows+=rows
for p in (Q/'logs').glob('*-resources.jsonl'):resources += [json.loads(x) for x in p.read_text().splitlines()]
def norm(t):return ''.join(t.split())
def lev(a,b):
 v=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  w=[i]+[0]*len(b)
  for j,y in enumerate(b,1):w[j]=min(w[j-1]+1,v[j]+1,v[j-1]+(x!=y))
  v=w
 return v[-1]
def metric(rows,kind):
 expected=[s for s in samples if s['kind']==kind];chosen={r['sample_id']:r for r in rows if r['kind']==kind};ok=[r for r in chosen.values() if r['status']=='ok'];labelled=kind!='real';strict=ci=ed=0
 if labelled:
  for s in expected:
   r=chosen.get(s['id']);pred=norm(r['text']) if r and r['status']=='ok' else '';gold=norm(s['expected_all']);strict+=bool(r and r['status']=='ok' and pred==gold);ci+=bool(r and r['status']=='ok' and pred.lower()==gold.lower());ed+=lev(pred.lower(),gold.lower())
 return {'expected':len(expected),'attempted':len(chosen),'successful':len(ok),'errors':sum(r['status']!='ok' for r in chosen.values()),'empty':sum(not norm(r['text']) for r in ok),'strict_correct':strict if labelled else None,'case_insensitive_correct':ci if labelled else None,'cer_case_insensitive':ed/sum(len(norm(s['expected_all'])) for s in expected) if labelled else None,'median_seconds':statistics.median(r['elapsed_seconds'] for r in ok) if ok else None,'p95_seconds':sorted(r['elapsed_seconds'] for r in ok)[max(0,__import__('math').ceil(.95*len(ok))-1)] if ok else None}
for engine in MAIN:
 rows=byengine.get(engine,[]);p=Q/'logs'/f'{engine}-summary.json';run=json.loads(p.read_text()) if p.exists() else {};meta=Q/'responses'/engine/'metadata.json';meta=json.loads(meta.read_text()) if meta.exists() else {}
 summary[engine]={'title':NAMES[engine],'groups':{k:metric(rows,k) for k in ['clean_control','legacy_labelled','real']},'strata':{k:{'n':sum(s['kind']=='legacy_labelled' and s['stratum']==k for s in samples),'correct_ci':sum(r['status']=='ok' and norm(r['text']).lower()==lookup[r['sample_id']]['expected_all'].lower() for r in rows if r['kind']=='legacy_labelled' and lookup[r['sample_id']]['stratum']==k)} for k in ['latin','mixed','chinese']},'run':run,'metadata':meta,'sampled_peak_rss_bytes':max([run.get('worker_tree_peak_rss_bytes',0)]+[r['worker_rss_bytes'] for r in rows])}
trials={k:{'attempted':len(rows),'errors':collections.Counter(r.get('error','') for r in rows if r['status']!='ok')} for k,rows in byengine.items() if k not in MAIN}
verification=json.loads((Q/'verification.json').read_text()) if (Q/'verification.json').exists() else {}
result={'generated_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'manifest':'manifest.json','engines':summary,'retained_trials':trials,'total_records':len(allrows),'resource_samples':len(resources),'min_available_ram_gib':min((r['host_available_bytes']/1024**3 for r in resources),default=None),'verification':verification}
(Q/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
columns=['engine','sample_id','group','stratum','expected','prediction','status','strict_match','case_insensitive_match','seconds','error','response_file']
with (Q/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
 for r in allrows:
  s=lookup[r['sample_id']];known=s['expected_all'] is not None
  w.writerow(dict(engine=r['engine'],sample_id=s['id'],group=s['kind'],stratum=s.get('stratum',''),expected=s['expected_all'],prediction=r['text'],status=r['status'],strict_match=(r['status']=='ok' and norm(r['text'])==s['expected_all']) if known else '',case_insensitive_match=(r['status']=='ok' and norm(r['text']).lower()==s['expected_all'].lower()) if known else '',seconds=round(r['elapsed_seconds'],4),error=r.get('error',''),response_file=f'responses/{r["engine"]}/{s["id"]}.json'))
esc=lambda s:html.escape(str(s))
def pct(n,d):return f'{n}/{d}（{n/d:.1%}）'
def img(path):return 'data:image/png;base64,'+base64.b64encode((Q/path).read_bytes()).decode()
def ms(s):return f'{s*1000:.1f}' if s is not None else '—'
body=[]
def add(s):body.append(s)
add('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>本机 OCR 验证码实测报告</title><style>body{font:15px/1.8 system-ui,"Noto Sans CJK SC",sans-serif;color:#182638;max-width:1500px;margin:35px auto;padding:0 28px;background:#f6f8fb}h1,h2,h3{color:#123b62}h1{font-size:30px}section{background:white;padding:24px;margin:22px 0;border-radius:12px;border:1px solid #d9e2ec}.hint{background:#fff5de;padding:16px;border-left:4px solid #d59a22}table{border-collapse:collapse;width:100%;margin:16px 0;font-size:13px}td,th{padding:10px;border:1px solid #dbe3ec;text-align:left;vertical-align:top}th{background:#edf2f7}code,pre{font-family:ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}img{image-rendering:auto;max-width:100%;background:white}.error{color:#a52828}.ok{color:#177046}.small{font-size:13px;color:#506174}summary{cursor:pointer;font-weight:600;padding:12px;background:#edf2f7}details{margin:12px 0}a{color:#136bb6}.wide{overflow-x:auto}</style><h1>本机 OCR 验证码实测报告</h1>''')
add(f'<p>测试对象：ticket-captcha 本地验证码 · 日期：2026年11月30日 · 报告生成：{esc(result["generated_at"])} · 独立目录：<code>{esc(Q)}</code></p>')
# Rankings only among full completed engines, exclude missing/init failures.
ranked=sorted([(v['groups']['legacy_labelled']['case_insensitive_correct'],k) for k,v in summary.items() if v['groups']['legacy_labelled']['attempted']==31 and v['groups']['legacy_labelled']['errors']==0],reverse=True)
add('<section><h2>测试结论</h2>')
if ranked:
 best,k=ranked[0];add(f'<p><strong>在本次31张有标签的历史验证码上，最高整串命中为 {pct(best,31)}，由 {esc(NAMES[k])} 获得（忽略英文字母大小写）。</strong>这是一组分层抽取的小样本，不能代表当前网站的成功率。各模型的完整预测与错误样本均在本报告后文保留。</p>')
add('<p>领先结果主要来自英文数字：Muggle Captcha 在12张英文数字样本中命中10张（83.3%），在本次12张混合、7张纯中文中均无整串命中。该模型在4张清晰对照图上也无整串命中，说明其适用范围很窄，不能据此作为通用OCR直接替换。PP-OCR与Tesseract原图配置均能命中4张清晰对照，但在31张历史验证码上均无整串命中。</p>')
add('<p><strong>普通 OCR 可以读清晰文字，但对这类低分辨率、扭曲、彩色干扰验证码，效果需要专门验证。</strong>本次分别测试普通文字识别、验证码模型和视觉语言 OCR；同时比较原图与放大图。直接放大只能改变输入尺度，不能补回已经丢失的笔画，也不能自动完成“按指定颜色取字”的业务步骤。</p>')
add('<p><strong>当前新样本的业务准确率仍待人工标注验证。</strong>22张新采集验证码只做输出展示和可用性测试，不提供虚构的准确率；现有模型未经本轮微调，测试也未向查验网站提交任何验证码。</p></section>')
add('<section><h2>样本、真值与测试范围</h2><p><strong>共冻结57张图片，先测清晰对照，再测历史带标签验证码，最后测当前采集样本。</strong>图片在任何模型运行前复制到本次独立目录并登记SHA-256，文件名使用匿名编号，识别请求不提供标签答案。</p><table><tr><th>分组</th><th>数量</th><th>来源和用途</th><th>限制</th></tr><tr><td>C01—C04 清晰对照</td><td>4</td><td>已知文本生成：数字、英文、中文、中英数字混合；检查接口是否正常识字</td><td>用于链路验证，不代表验证码难度</td></tr><tr><td>L01—L31 历史有标签</td><td>31</td><td>既有 fpyzm/datasets/test：纯英文数字12、混合12、纯中文7；从归一化数组还原原始像素</td><td>原标签未逐字重审；测试集与历史权重的独立性未得到证明；类别比例为分层抽样比例</td></tr><tr><td>R01—R22 当前采集</td><td>22</td><td>ticket-captcha/dataset/origin：黑6、红6、蓝6、黄4；仅固定已有文件</td><td>无可靠人工真值，不计准确率；颜色前缀是任务提示，不是字符标签</td></tr></table>')
add('<p><strong>整串准确率以31张历史样本为分母，字符错误率按编辑距离计算。</strong>仅去除输出空白；严格指标保留大小写，另列忽略大小写的指标。历史数据的字母标签普遍为小写，而图中字形常为大写，因此两种结果同时保留；不进行易混字符替换、不截取答案长度、不使用词典纠错。CER = 总编辑距离 / 标签总字符数，越低越好；插入较多时可超过100%。接口错误和缺测不会算作正确。</p>')
add('<p><strong>本轮主指标是整图全部字符识别，不是最终按颜色选择后的提交成功率。</strong>标签清单保留历史逐字颜色与目标色信息，但通用 OCR 输出未被拼接成“已完成颜色筛选”的业务结果。新旧数据在分辨率、字体、背景、字符数量上存在差异，结果应按组解读。</p></section>')
add('<section><h2>正式对比结果</h2><p>耗时为成功调用的中位数，包含本地推理或本机HTTP往返，不含模型初始化、主动限速等待和预先放大图片。GPU服务已有模型常驻，CPU新进程的启动开销另存metadata.json。不同部署方式下的耗时只作本机参考，不作为公平的算力效率排名。</p><div class="wide"><table><tr><th>引擎/配置</th><th>清晰对照，严格</th><th>历史整串，严格</th><th>历史整串，忽略大小写</th><th>历史CER，忽略大小写</th><th>历史单张中位/ms</th><th>当前22张：成功/空输出</th><th>正式接口错误/57</th></tr>')
for k,v in summary.items():
 a=v['groups']['clean_control'];b=v['groups']['legacy_labelled'];c=v['groups']['real'];errs=sum(g['errors'] for g in v['groups'].values());add(f'<tr><td>{esc(v["title"])}</td><td>{pct(a["strict_correct"],4)}</td><td>{pct(b["strict_correct"],31)}</td><td>{pct(b["case_insensitive_correct"],31)}</td><td>{b["cer_case_insensitive"]:.1%}</td><td>{ms(b["median_seconds"])}</td><td>{c["successful"]}/22；空{c["empty"]}</td><td>{errs}；已执行{sum(g["attempted"] for g in v["groups"].values())}</td></tr>')
add('</table></div><p class="small">“成功”指调用返回正常，并不表示文字正确；空输出也是有效响应，但与非空真值不匹配。正式PP-OCR使用每张前等待0.5秒的保守节奏，最初的快速串行试跑单独记录，不纳入本表。</p><h3>历史样本按文字类型分组</h3><table><tr><th>引擎/配置</th><th>英文数字12张</th><th>混合12张</th><th>中文7张</th></tr>')
for v in summary.values():add('<tr><td>'+esc(v['title'])+'</td>'+''.join('<td>'+pct(v['strata'][k]['correct_ci'],v['strata'][k]['n'])+'</td>' for k in ['latin','mixed','chinese'])+'</tr>')
add('</table></section>')
add('<section><h2>资源控制与服务状态</h2><p><strong>全部识别请求串行执行，未新增GPU模型，也未启动、重启或停止原有服务。</strong>CPU模型在独立子进程内运行，屏蔽CUDA、限制计算线程；每个引擎运行结束后退出进程释放资源。复用测试前已经运行的 PP-OCR、GLM-OCR 和 PaddleOCR-VL 服务。其他业务服务和数据未参与本轮测试。</p><p>保护阈值：子进程树观测RSS超过6GiB、可用系统内存低于16GiB时终止本轮自有进程；GPU请求前要求3号卡至少空闲6144MiB，图像最大880×240（4倍清晰对照），输出上限64 tokens，单次HTTP超时60秒；一旦超时或触发资源阈值即停止该引擎的后续请求。每0.5秒记录CPU进程与系统内存，约每3秒记录整机GPU占用。</p>')
add(f'<p>本轮保留资源采样 {len(resources)} 条，观测到的最低可用系统内存 {result["min_available_ram_gib"]:.2f} GiB。峰值为采样和单次调用结束记录中的最大RSS，短时峰值可能未被采到；API进程RSS只代表客户端，不包含常驻服务，因此不能据此把服务模型称为低内存模型。GPU占用包含其他已有任务，不将整卡变化归因于本次测试。</p><table><tr><th>配置</th><th>运行位置</th><th>观测进程RSS最大/MiB</th><th>引擎运行退出码</th><th>主动终止原因</th></tr>')
for k,v in summary.items():
 loc='既有CPU服务（客户端RSS）' if k.startswith('ppocr') else '既有GPU3服务（客户端RSS）' if k in ['glm_up4','paddlevl_up4'] else '临时CPU进程（每引擎结束退出）';run=v['run'];add(f'<tr><td>{esc(v["title"])}</td><td>{loc}</td><td>{v["sampled_peak_rss_bytes"]/1024**2:.1f}</td><td>{esc(run.get("returncode","未执行"))}</td><td>{esc(run.get("termination_reason") or "无")}</td></tr>')
add('</table>')
add('<p><strong>服务及数据核验结果：</strong><code>'+esc(json.dumps(verification,ensure_ascii=False))+'</code></p>')
add('<p class="small">OOM结论仅限本次测试记录、容器OOM标志/重启状态及相关服务日志核查，不能承诺任意后续负载均不会OOM。没有为测试临时启动长期服务，测试结束后只需确认本次CPU子进程已退出。</p></section>')
add('<section><h2>异常记录与处理</h2><p><strong>保留初次失败，再以调整后的测试脚本验证，不修改服务或模型。</strong>初次PP-OCR快速串行请求耗尽其每秒8次的令牌桶额度，返回429；调整到每次请求前等待0.5秒后重测。Muggle独立环境首次启动时缺少测试脚本依赖psutil，脚本改用只读/proc采样，未安装依赖或改动环境。首次日志保留如下，服务限流不作为识别错误归因。</p><pre>'+esc(json.dumps(trials,ensure_ascii=False,indent=2))+'</pre><p>初始化失败日志：<a href="logs/muggle_ocr.log">muggle_ocr.log</a>、<a href="logs/muggle_captcha.log">muggle_captcha.log</a>；初版适配脚本保留为 scripts/worker-v1.py。若正式测试仍有其他错误，见逐条JSON与CSV中的error字段。</p></section>')
add('<section><h2>逐图结果与原始证据</h2><p>以下包含全部57张图和正式配置的输出。真实无标签样本只展示，避免凭肉眼印象判定机器正确。所有原始HTTP响应、标准输出、错误堆栈、耗时和请求参数均可从每条记录链接读取。</p>')
for s in sorted(samples,key=lambda s:({'clean_control':0,'legacy_labelled':1,'real':2}[s['kind']],s['id'])):
 truth='无人工真值，不评分' if s['expected_all'] is None else s['expected_all'];add(f'<details><summary>{esc(s["id"])} · {esc(s["kind"])} · 真值：{esc(truth)}</summary><p><img width="360" src="{img(s["image"])}" alt="{s["id"]}验证码"></p><p class="small">原始尺寸：{__import__("PIL.Image",fromlist=["Image"]).open(Q/s["image"]).size}；提示颜色：{esc(s["color_instruction"])}；SHA-256：{esc(s["sha256"])}</p><table><tr><th>配置</th><th>输出（原文）</th><th>状态/忽略大小写命中</th><th>耗时/ms</th><th>原始记录</th></tr>')
 for k in MAIN:
  r=next((r for r in byengine.get(k,[]) if r['sample_id']==s['id']),None)
  if r is None:add('<tr><td>'+esc(NAMES[k])+'</td><td colspan="4">未执行</td></tr>');continue
  known=s['expected_all'] is not None;hit=(norm(r['text']).lower()==s['expected_all'].lower()) if known else None;status='错误：'+r.get('error','') if r['status']!='ok' else ('命中' if hit else '未命中') if known else '返回成功，未评分';add(f'<tr><td>{esc(NAMES[k])}</td><td><code>{esc(r["text"])}</code></td><td>{esc(status)}</td><td>{ms(r["elapsed_seconds"])}</td><td><a href="responses/{k}/{s["id"]}.json">JSON</a></td></tr>')
 add('</table></details>')
add('</section><section><h2>结果的业务含义与下一步</h2><p><strong>本轮结果适合选型筛查，尚不足以决定上线方案。</strong>即使某一引擎在历史样本中领先，也需要在当前验证码上补齐盲标真值，按整串全对和指定颜色最终答案分别评估。不能用多模型输出一致来代替人工真值，也不能把低字符错误率直接等同于一次查验成功。</p><p><strong>若继续微调，应优先统一数据、标签和评测口径。</strong>当前 ticket-captcha 的训练/服务链路和历史 fpyzm 模型不是同一个项目；本次只测已有可运行权重，不把随机初始化模型计入比较。后续可建立独立人工验收集，覆盖红黄蓝黑、混合字符、扭曲和干扰，训练前冻结验收集，再判断专用小模型是否真正优于现有OCR。</p><p><strong>测试产物已集中保留，便于复核和复测。</strong>本报告采用自包含图片，直接打开即可浏览；逐图原始记录、资源日志和复测脚本保留在同一目录，未覆盖历史测试结果。</p><p><a href="results.csv">全量结果CSV</a> · <a href="summary.json">汇总JSON</a> · <a href="manifest.json">冻结样本与标签清单</a> · <a href="inventory.json">环境与引擎清单</a> · <a href="resource-policy.json">资源保护参数</a> · <a href="services-before.json">服务测试前状态</a> · <a href="services-after.json">服务测试后状态</a> · <a href="verification.json">只读及状态核验</a></p></section></html>')
(Q/'OCR测试报告.html').write_text(''.join(body),encoding='utf-8');print('Report generated',len(allrows),'records',len(resources),'resource samples');print('Rank',ranked)
