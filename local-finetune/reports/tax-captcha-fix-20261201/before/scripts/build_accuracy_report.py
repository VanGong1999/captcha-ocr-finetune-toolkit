#!/usr/bin/env python3
"""Rebuild the self-contained experiment report, without model execution.

Only reads recorded evidence. New MPS runs require summary.json AND exit-code=0.
Never opens new test59 predictions. Figures use matplotlib's noninteractive CPU backend.

Optional aggregate inputs:
  --candidate-rollup JSON (repeatable): list, or {candidates: [...]}; each item
    has name, source_checkpoint[_sha256], config, metrics.val.{full_text,fusion}.
    Business primary metric must explicitly contain nonempty_accepted_exact.
  --historical-reference JSON (repeatable): {locked_before_reference: true,
    models: [{name, metrics: {full: {...}, target: {...}}, groups: {...}}]}.
    These are aggregate statistics only. No per-image predictions are opened.
"""
from pathlib import Path
import argparse, base64, datetime, hashlib, html, json, re, textwrap, shlex, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

PROJECT = Path(__file__).resolve().parents[1]
OCR = PROJECT.parent
SOURCES = {}

def esc(value):
    return html.escape(str(value), quote=True)

def read(path, default=None):
    path = Path(path)
    if not path.exists(): return default
    raw = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)

def text(path):
    path = Path(path)
    if not path.exists(): return ''
    raw = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(raw).hexdigest()
    return raw.decode(errors='replace')

def table(head, rows):
    def display(x):
        return '不适用' if x is None else f'{x:.6g}' if isinstance(x,float) else str(x)
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(display(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def para(value, cls=''):
    return '<p class="'+cls+'">'+esc(value)+'</p>'

def payload(value):
    return '<pre>'+esc(json.dumps(value, ensure_ascii=False, indent=2))+'</pre>'

def metric(m):
    if not m: return ['待完成']*5
    n=m.get('samples',m.get('n')); k=m.get('accepted_exact',m.get('exact'))
    return [f'{k}/{n}', f'{k/n:.2%}' if n else '无样本', f"{m.get('cer',0):.6f}", m.get('raw_case_exact','未单列'),m.get('needs_review','未单列')]

def business_metric(m):
    """Do not silently relabel string exact as accepted, nonempty business exact."""
    n=m.get('n',m.get('samples',0));k=m.get('nonempty_accepted_exact')
    return [f'{k}/{n}' if k is not None else '未提供主口径',f'{k/n:.2%}' if k is not None and n else '不适用',m.get('cer'),m.get('exact',m.get('uppercase_exact','未单列')),m.get('nonempty_exact','未单列'),m.get('empty_prediction_count','未单列'),m.get('empty_truth_count','未单列'),m.get('needs_review_count',m.get('needs_review','未单列'))]

def reference_metric(m):
    # With zero empty truths, every correct accepted answer is necessarily nonempty.
    if 'nonempty_accepted_exact' not in m and m.get('empty_truth_count')==0 and 'accepted_exact' in m:
        m=dict(m,nonempty_accepted_exact=m['accepted_exact'])
    return business_metric(m)

def compact_record(value):
    if isinstance(value,list):return {'items':len(value),'details':'详见源JSON'} if len(value)>3 else [compact_record(x) for x in value]
    if isinstance(value,dict):return {k:compact_record(v) for k,v in value.items()}
    return value

def load_business_candidates(goal, explicit):
    paths=sorted((goal/'color-generic').glob('fixed-business-evaluation*/*rollup.json'),key=lambda p:p.stat().st_mtime)
    paths.extend(explicit);by_identity={}
    for path in paths:
        obj=read(path,[]);items=obj if isinstance(obj,list) else obj.get('candidates',[])
        for item in items:
            val=item.get('metrics',{}).get('val',{});target=val.get('fusion',val.get('target',{}))
            if 'nonempty_accepted_exact' not in target:continue
            if target.get('n',target.get('samples'))!=22:continue
            key=(item.get('source_checkpoint_sha256',item.get('source_checkpoint',item.get('name'))),json.dumps(item.get('config',{}),sort_keys=True))
            by_identity[key]=dict(item,report_path=str(path),target=target,full=val.get('full_text',val.get('full',{})))
    return sorted(by_identity.values(),key=lambda x:(-x['target']['nonempty_accepted_exact'],x['target'].get('cer',float('inf')),-x['full'].get('nonempty_accepted_exact',x['full'].get('exact',0)),x['full'].get('cer',float('inf')),x.get('name','')))

def grouped_metrics(obj, prefix=''):
    """Flatten explicitly supplied group aggregates, never derive them from predictions."""
    if not isinstance(obj,dict):return []
    if ('n' in obj or 'samples' in obj) and ('nonempty_accepted_exact' in obj or 'exact' in obj or 'accepted_exact' in obj):return [(prefix,obj)]
    result=[]
    for key,value in obj.items():
        if isinstance(value,dict):result.extend(grouped_metrics(value,prefix+'/'+key if prefix else key))
    return result

def image(path, caption, css_class=''):
    path=Path(path)
    if not path.exists(): return para('图件待生成：'+str(path))
    data=path.read_bytes(); SOURCES[str(path)]=hashlib.sha256(data).hexdigest()
    return '<figure class="'+esc(css_class)+'"><img alt="'+esc(caption)+'" src="data:image/png;base64,'+base64.b64encode(data).decode()+'"><figcaption>'+esc(caption)+'<br><span class="path">'+esc(path)+'</span></figcaption></figure>'

def save(fig, charts, name):
    fig.tight_layout(pad=1.4)
    path=charts/(name+'.png'); fig.savefig(path,dpi=175,bbox_inches='tight',facecolor='white')
    fig.savefig(charts/(name+'.svg'),bbox_inches='tight',facecolor='white'); plt.close(fig)
    return path

def paddle_curve(path):
    rows=[]
    pattern=r'epoch: \[(\d+)/\d+\], global_step: (\d+), lr: ([\d.eE+-]+).*?CTCLoss: ([\d.eE+-]+), NRTRLoss: ([\d.eE+-]+), loss: ([\d.eE+-]+)'
    for line in text(path).splitlines():
        m=re.search(pattern,line)
        if m: rows.append([float(v) for v in m.groups()])
    return rows

def section(parts, title, body):
    key='section-'+str(len(parts)+1)
    parts.append((key,title,'<section id="'+key+'"><h2>'+esc(title)+'</h2>'+body+'</section>'))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-root',type=Path,default=Path('/path/to/captcha-assets/accuracy-goal/runs'))
    ap.add_argument('--output',type=Path,default=PROJECT/'reports/accuracy-goal/完整实验报告.html')
    ap.add_argument('--candidate-rollup',type=Path,action='append',default=[],help='Additional aggregate candidate rollup JSON; no prediction files')
    ap.add_argument('--historical-reference',type=Path,action='append',default=[],help='Explicitly supplied locked historical aggregate; never a new blind test')
    ap.add_argument('--selection-lock',type=Path,default=PROJECT/'reports/accuracy-goal/final-selection-lock.json')
    ap.add_argument('--bundle',type=Path,help='Inference bundle evidence only; defaults to final-model.json bundle or selected/20261201-v2')
    ap.add_argument('--verification-report',type=Path,action='append',default=[],help='Explicit final tests/artifact/backup aggregate JSON (repeatable)')
    args=ap.parse_args(); goal=PROJECT/'reports/accuracy-goal'; charts=args.output.parent/'charts'; charts.mkdir(parents=True,exist_ok=True)
    for path in [Path('/System/Library/Fonts/STHeiti Light.ttc'),Path('/System/Library/Fonts/STHeiti Medium.ttc')]:
        if path.exists():
            font_manager.fontManager.addfont(str(path));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(path)).get_name();break
    plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'font.size':10})
    h=read(goal/'history-evidence.json'); old=h['old_ocr']['engines']; real=read(PROJECT/'reports/real-20261201/result.json')
    synthetic_data=read(goal/'synthetic-original-v1/verification.json')
    business_candidates=load_business_candidates(goal,args.candidate_rollup)
    references=[]
    for path in args.historical_reference:
        obj=read(path)
        if not obj or obj.get('locked_before_reference') is not True:raise ValueError('Historical aggregate must explicitly confirm locked_before_reference=true: '+str(path))
        references.append((path,obj))
    policies=sorted(goal.glob('final-selection-policy*.json'),key=lambda p:p.stat().st_mtime)
    latest_policy=read(policies[-1]) if policies else None
    selection_lock=read(args.selection_lock)
    lock_sidecar=text(Path(str(args.selection_lock)+'.sha256')).split()
    lock_sha=hashlib.sha256(args.selection_lock.read_bytes()).hexdigest() if selection_lock else None
    if selection_lock and lock_sidecar and lock_sidecar[0]!=lock_sha:raise ValueError('Selection lock checksum mismatch')
    if selection_lock:
        eligible={v['id'] for v in selection_lock['variants']}
        business_candidates=[x for x in business_candidates if x['name'] in eligible]
    final_model=read(goal/'final-model.json',{})
    bundle=args.bundle or Path(final_model.get('bundle') or args.run_root.parent/'selected/20261201-v2')
    bundle_verification=read(bundle/'verification.json')
    bundle_manifest=read(bundle/'manifest.json',[])
    bundle_provenance=read(bundle/'provenance.json',{})
    final_verifications=[(path,read(path)) for path in args.verification_report]
    paired=read(goal/'paired-reference-comparison.json') if references else None
    error_root=goal/'historical-reference-locked-v1/lr3e5-fullbest/error-analysis'
    error_analysis=read(error_root/'analysis.json') if references else None
    complete=[]; pending=[]; engineering_probes=[]
    if args.run_root.exists():
        for run in sorted(args.run_root.iterdir()):
            if not run.is_dir(): continue
            summary=read(run/'summary.json'); code=text(run/'exit-code.txt').strip();config=read(run/'config.json',{})
            probe=read(run/'report.json')
            if probe and 'resumed_second_loss' in probe:
                engineering_probes.append((run,probe));continue
            if summary and code=='0':
                history=read(run/'history.json',[]);best=read(run/'best.json',{})
                complete.append(dict(path=run,summary=summary,config=config,history=history,best=best))
            else: pending.append((run.name,'失败/中断' if code and code!='0' else '待完成；不纳入结果排名',str(run)))
    colors=read(goal/'color-v1/final-report.json',{})
    generic=[]
    for path in sorted((goal/'color-generic').glob('*/report.json')):
        g=read(path); prov=g.get('source',{}); source_run=prov.get('source_run')
        if source_run and Path(source_run) not in [r['path'] for r in complete]: continue
        if 'fusion' in g: generic.append((path.parent.name,g,path))
    mobile=next((r for r in complete if r['path'].name=='mps-ctc-lr1e4-v1'),None)
    parts=[];body=''
    body+=para('本报告汇总旧离线引擎比较、公开文档研究、Paddle本地微调和新的PyTorch MPS识别及颜色算法实验。数值均从已保存JSON或训练日志读取；生成报告不会执行模型、训练或修改标签。')
    body+=para('当前结论仍受小样本和反复开发验证限制。完整文字与指定颜色答案是两个不同目标；验证集只有22张且没有黄色。test59已经曝光，后续只能标为历史参考，不是新的盲测。','notice')
    if selection_lock:
        winner=next(x for x in selection_lock['variants'] if x['id']==selection_lock['selected_variant']);vv=winner['validation'];full=vv['full_text'];target=vv['fusion']
        body+=para(f"最终模型与颜色配置已锁定为{winner['id']}，epoch{winner['epoch']}；全文{full['exact']}/{full['n']}、CER {full['cer']:.6f}，CLI接受且非空目标答案{target['nonempty_accepted_exact']}/{target['n']}、CER {target['cer']:.6f}。参数搜索已停止。这是多轮开发验证结果，不能称独立泛化率。")
        fresh=next((x for x in selection_lock['variants'] if x['id']=='original-server-fullbest'),None)
        if fresh:
            base=fresh['validation']['fusion']
            body+=para(f"与fresh server相比，选中方案的业务整串命中为{target['nonempty_accepted_exact']}/{target['n']}，对照为{base['nonempty_accepted_exact']}/{base['n']}；目标CER分别为{target['cer']:.6f}与{base['cer']:.6f}。选择遵循整串命中优先的预先规则，并未声称所有指标同时更好。")
    summaryrows=[]
    pm=read(PROJECT/'reports/real-20261201/after-val/metrics.json')
    summaryrows.append(['Paddle mobile，完整文字',*metric(pm['full'])])
    for r in complete:
        if r['config'].get('data_kind')=='synthetic':continue
        m=r['best'].get('metrics',{})
        summaryrows.append([r['path'].name+'，完整文字',*metric(m.get('full'))])
    for item in business_candidates:
        m=item['target'];bm=business_metric(m);summaryrows.append([item['name']+'，业务颜色答案',bm[0],bm[1],f"{m['cer']:.6f}",'见主表',bm[-1]])
    body+=para('正文主业务口径为“预测非空、答案匹配且CLI status!=needs_review”的整串命中。全文识别仅作独立辅助指标，不能把更低的全文CER直接称作业务改善；旧string exact颜色分数仅留在后文诊断附表。')
    body+=table(['已完成方案/验证任务','对应任务整串命中','准确率','对应任务CER','strict命中','弃权'],summaryrows)
    if not business_candidates:body+=para('尚未有明确nonempty_accepted_exact的候选rollup，主业务结果待汇总；不把旧字符串命中冒充新主指标。')
    fig,axs=plt.subplots(1,2,figsize=(12,max(4.3,.52*max(len(business_candidates),len(complete)))))
    for ax,is_full in zip(axs,[True,False]):
        chosen=[r for r in summaryrows if ('完整文字' in r[0])==is_full]
        labels=[textwrap.fill(r[0].replace('mps-ctc-lr1e4-v1','MPS mobile').replace('mps-server-ctc-lr1e4-v1','MPS server').replace('mps-server-synthetic-then-real-v1','MPS server 合成→真实').replace('mps-mobile-v1','MPS mobile').replace('训练集校准颜色融合','颜色融合'),width=28) for r in chosen]
        vals=[int(r[1].split('/')[0])/int(r[1].split('/')[1]) for r in chosen]
        ax.barh(labels,vals,color='#327d81' if is_full else '#b77d42');ax.set_xlim(0,1)
        for y,(row,v) in enumerate(zip(chosen,vals)):ax.text(v+.015,y,row[1],va='center',fontsize=9)
        ax.set_xlabel('val整串准确率');ax.set_title('完整文字' if is_full else '指定颜色答案')
    body+=image(save(fig,charts,'00-current-validation'),'左：完整文字辅助指标。右：CLI接受且非空的指定颜色业务主指标；同一开发验证集22张，没有黄色，不代表独立泛化。')
    body+=para('新MPS整模型实验已从早期小算子探针推进到HF CTC-only识别网络训练。它使用新的优化器，结构与Paddle原始NRTR辅助双头不同，不能称为Paddle整套模型加Adam状态的等价迁移。GPU/CPU耗时的训练步数、模型、可训练参数和精度路径不同，不据此计算公平加速倍数。')
    if pending:body+='<h3>尚未完成的运行</h3>'+table(['run','状态','完整路径'],pending)
    remaining=[]
    if not references:remaining.append('锁定后一次历史参考汇总')
    if not bundle_verification or not bundle_verification.get('verified'):remaining.append('最终推理包一致性验收')
    if not final_verifications:remaining.append('最终测试、完整工件与备份汇总接入')
    if references:
        ref=references[-1][1];selected=next((x for x in ref.get('models',[]) if x['name']==ref.get('selected_variant')),None)
        if selected:
            m=selected['metrics']['target'];f=selected['metrics']['full'];body+=para(f"锁定后一次历史参考：选中模型业务目标{m['accepted_exact']}/{m['samples']}（{m['accuracy']:.2%}），CER {m['cer']:.6f}；全文{f['accepted_exact']}/{f['samples']}，CER {f['cer']:.6f}。该集合此前已曝光，结果不作为新的独立泛化率，也未据此重选模型或门控。")
    body+=para('本报告为生成时快照。整模型MPS训练与有限范围恢复已经实测；跨进程GPU确定性和MPS到CUDA位级等价不作声明。'+('当前尚待接入的验收材料：'+'、'.join(remaining)+'。' if remaining else '当前传入的验收材料均在后文逐项列示。'))
    body+=para('原项目风格合成数据已完成生成与完整性核验，但生成成功不代表真实准确率提升。原CaptchaGenerator因字体不含“䜣”而初始化失败的记录保留；wrapper按原完整词表、字体cmap与官方字典过滤，未按验证错字定向生成。合成训练进行中或完成情况见第8节；合成验证单独报告，绝不混入真实22图比较。' if synthetic_data else '新一轮原项目风格合成增强仍在准备；过滤不支持字形的wrapper需要验证，本版不把计划列为已完成准确率实验。')
    section(parts,'1. 当前结果与证据边界',body)

    data=real['data'];rows=[]
    for split in ['train','val','test']:
        c=data['split_color_counts'][split];rows.append([split,data[split],*[c.get(k,0) for k in ['black','blue','red','yellow']],data['unique_characters'][split]])
    body=para('原始采集文件1484张，最早按PNG文件SHA归并为1482个唯一文件；旧评测已出现的22张真实图固定留在test。本轮另以解码BGR像素及shape复核，1482个像素身份均唯一、跨split重复为0，两种核验口径不能混称。后续人工审核得到328条可用真实标签，247/22/59沿用冻结划分；7条无法辨认记录排除。自动草稿不导入真值。')+table(['集合','图数','黑','蓝','红','黄','不同字符'],rows)
    decoded_audit=read(goal/'real-decoded-pixel-audit.json')
    if decoded_audit:body+=payload(decoded_audit)
    body+=para('长度分布也不均衡：train247中6字符150张、4字符97张；val22中6字符14张、4字符8张。颜色不均衡使总分主要由黑色和蓝色决定。val的红色仅2张、黄色0张，完整文字与颜色答案均不能声称已验证黄色。')
    body+=para('strict保留原始字母大小写；统一大小写指标按ASCII大写比较，仍保留strict。accepted exact还要求输出不处于needs_review弃权状态。CER为总编辑距离/真值字符总数，插入多时可以大于1。目标答案只含指定颜色字符，可能为空；模型空预测与人工确认空真值必须分别处理。')
    fig,axs=plt.subplots(1,2,figsize=(10.5,3.5));names=['train','val','历史test'];cs=['black','blue','red','yellow'];bottom=[0,0,0]
    for c,col in zip(cs,['#364152','#276ba0','#cc604b','#d6ad37']):
        vals=[data['split_color_counts'][s].get(c,0) for s in ['train','val','test']];axs[0].bar(names,vals,bottom=bottom,label=c,color=col);bottom=[a+b for a,b in zip(bottom,vals)]
    axs[0].legend(fontsize=8);axs[0].set_ylabel('图数');axs[0].set_title('冻结真实数据：目标颜色分布')
    axs[1].bar(['train长度4','train长度6','val长度4','val长度6'],[97,150,8,14],color=['#479a8c','#479a8c','#a484bb','#a484bb']);axs[1].tick_params(axis='x',rotation=20);axs[1].set_title('标签长度偏斜');body+=image(save(fig,charts,'01-dataset'),'图1：图数是原图数量；验证集完全缺少黄色。')
    section(parts,'2. 数据、任务与评分口径',body)

    body=para('最早的1.md定位旧项目为自定义CNN＋双向GRU＋CTC，加载兼容权重才属于继续训练。随后讨论了Mac CPU、PyTorch MPS以及4090接续；这些是路线建议，不是当时已经完成的GPU实验。旧离线测试先实测通用引擎，确认清晰文档或合成图片上的强项不能直接外推到干扰验证码。')
    rows=[]
    for k,v in old.items():
        g=v['groups'];l=g['legacy_labelled'];r=g['real'];rows.append([v['title'],str(l['strict_correct'])+'/31',str(l['case_insensitive_correct'])+'/31',f"{l['cer_case_insensitive']:.6f}",str(g['clean_control']['strict_correct'])+'/4',f"{r['successful']} / {r['empty']}"])
    body+=table(['引擎/配置','历史strict','历史CI','历史CI CER','清晰对照strict','真实成功/空输出'],rows)
    body+=para('31条旧标签包含12条英文数字、12条混合、7条中文，来自历史测试集且未独立重标；22张当前真实图当时未标注，只能报告响应和空输出；4条清晰合成控制用于排查基础能力。旧标签常小写而图中字形常大写，因此必须同时保留strict和CI。最高CI整串10/31属于该历史小样本，不能视为当前网站成功率。')
    fig,ax=plt.subplots(figsize=(10,5));labels=[v['title'] for v in old.values()];strict=[v['groups']['legacy_labelled']['strict_correct'] for v in old.values()];ci=[v['groups']['legacy_labelled']['case_insensitive_correct'] for v in old.values()];y=list(range(len(labels)));ax.barh([x-.18 for x in y],strict,height=.34,label='strict');ax.barh([x+.18 for x in y],ci,height=.34,label='CI');ax.set_yticks(y,labels);ax.set_xlim(0,31);ax.set_xlabel('历史整串命中 / 31');ax.legend();body+=image(save(fig,charts,'02-old-ocr'),'图2：历史旧标签，不含当时未标注的22张真实图。')
    section(parts,'3. 旧OCR离线引擎对比与误判纠正',body)

    pub=h['public_document'];rows=[]
    for name,v in pub['engines'].items():
        g=v['groups'];rows.append([name,f"{g['printed'].get('cer',0):.4f}",f"{g['handwritten'].get('cer',0):.4f}",g['table'].get('teds'),g['table'].get('teds_structure'),g['formula'].get('latex_cer')])
    body=para(pub['protocol'])+para('公开demo区域共16图，印刷、手写、表格和公式各4。文本使用NFKC和去空白但保留case与标点；表格保留符号规范化前结果并单独展示结构口径。此处不是完整OmniDocBench总分，LaTeX编辑距离不是公式CDM。144次正式调用及3次诊断全部状态OK，其中1条GLM因长度上限截断；服务健康与原输入哈希另有审计。')
    body+=table(['配置','印刷CER','手写CER','TEDS','结构TEDS','LaTeX CER'],rows)
    section(parts,'4. 公开文档研究与验证码任务的差异',body)

    body=para('主路线先保留官方PP-OCRv5_mobile_rec与原字表，使用原生arm64 Python3.12和Paddle3.3 CPU。官方PaddleOCR v3.3.2固定commit及逐文件Git blob校验避免下载失败后混入未知来源。后来的MPS路线使用固定HF revision与safetensors，是独立的新训练实现。')
    body+=table(['方案','识别结构与损失','更新/冻结','选择理由与限制'],[
        ['旧自定义Paddle','CNN＋BiGRU＋CTC','视旧代码配置','作为原项目背景，非当前官方微调模型'],
        ['Paddle mobile CPU','PPLCNetV3＋SVTR CTC＋NRTR；MultiLoss','冻结BN运行统计，保留BN可学习参数','保留原字表和968状态项；CPU训练已实测'],
        ['HF mobile MPS','官方HF识别CTC-only；torch CTCLoss','冻结BN；以requires_grad为准','GPU完整网络训练已实测；新优化器，无Paddle NRTR/Adam等价恢复'],
        ['HF server MPS','独立server识别配置，CTC-only','冻结BN运行统计；freeze_at配置不等于实际参数冻结','参数是否可训练以requires_grad探针为准；与mobile结构不同'],
        ['HSV＋定位融合','全文CTC字符位置→局部颜色→目标字符；置信差门控旧HSV','颜色参数只在train校准','使文字识别与颜色判断分开；黑描边、噪点和错位仍可能失败']])
    body+=para('Paddle CTCLoss接受原始logits，内部做softmax；PyTorch CTCLoss需要log_softmax。重复标签必须满足T≥L＋相邻重复数。NRTR的blank/unk/BOS/EOS与CTC标签不同，不能混用。官方SVTR use_guide=True时，CTC分支本身不回传backbone；完整MultiLoss的共享主干梯度来自NRTR，不能简单删除辅助头再声称保留相同训练。冻结BN也不能把全网切eval，否则双头输出与损失路径都会改变。')
    probes=[]
    for name in ['migration-probe-v1','server-migration-v1']:
        p=args.run_root.parent/name/'report.json';q=read(p)
        if q: probes.append((name,q,p))
    if probes:
        body+='<h3>从算子探针推进到完整HF网络探针</h3>'+table(['探针','CPU/MPS概率最大误差','有限梯度tensor数','分类头更新','保存并CPU载入'],[[n,q['cpu_mps_probability_max_abs_error'],q['finite_gradient_tensors'],q['classification_head_updated'],q['whole_model_checkpoint_saved_and_cpu_loaded']] for n,q,p in probes])
        body+=para('这比早期仅卷积/CTC算子测试更进一步，但仍只证明所选HF网络路径。BGR/RGB基线差异用于检查预处理；微调使用run config记录的通道顺序。没有把Paddle双头和Adam状态转换为等价MPS实现。')
    dispatch=read(goal/'torch-ctc-dispatch.json')
    if dispatch:
        body+='<h3>原生CTC内核的运行时注册证据</h3>'+payload(dispatch)
        body+=para('这是Torch2.15运行时dispatch registry，不是profiler轨迹。CTC及反向的普通和Tensor overload均注册MPS kernel；结合禁用fallback后的整模型梯度、优化和恢复实测，当前路线没有缺少CTC kernel的证据。因此无需为此另写自定义Metal CTC。项目自编算法主要是CTC对齐的字符颜色定位与置信门控，已有Paddle穷举CTC和有限差分用于核对数学语义。')
    benchmarks=[]
    for p in sorted(goal.glob('benchmark-*/benchmark.json')):
        q=read(p)
        if q and q.get('records'):benchmarks.append((p,q))
    if benchmarks:
        body+='<h3>控制变量的CPU/MPS计算计时</h3>'
        body+=para('这组探针在同一个HF模型、同一BGR输入batch、FP32和冻结BN统计下比较CPU与MPS。CPU固定2线程，每组预热3次、同步计时10次，报告中位数。训练步包含完整优化器更新；排除图像读取、预处理、验证和checkpoint保存。结论仅适用于所测配置，不是端到端实验总速度。精度提升还伴随训练结构、损失和学习率等变化，不能单独归因于GPU。')
        benchrows=[];fig,axs=plt.subplots(len(benchmarks),1,figsize=(11,3.8*len(benchmarks)),squeeze=False)
        for ax,(p,q) in zip(axs.flat,benchmarks):
            pairs=[];records=q['records']
            for mode in ['inference','training_step']:
                for batch in sorted(set(x['batch'] for x in records)):
                    cpu=next((x for x in records if x['mode']==mode and x['batch']==batch and x['device']=='cpu'),None)
                    mps=next((x for x in records if x['mode']==mode and x['batch']==batch and x['device']=='mps'),None)
                    if cpu and mps:
                        ratio=cpu['median_seconds']/mps['median_seconds'];label=('推理' if mode=='inference' else '训练步')+f' batch{batch}'
                        benchrows.append([p.parent.name,label,q['threads'],q['warmup'],q['repeats'],f"{cpu['median_seconds']:.6f}",f"{mps['median_seconds']:.6f}",f'{ratio:.2f}x',cpu['trainable_parameters'],cpu['total_parameters']])
                        pairs.append((label,cpu['median_seconds'],mps['median_seconds'],ratio))
            ys=list(range(len(pairs)));ax.barh([y-.18 for y in ys],[x[1] for x in pairs],height=.34,label='CPU 2 threads',color='#617e9c');ax.barh([y+.18 for y in ys],[x[2] for x in pairs],height=.34,label='MPS',color='#2d9982');ax.set_yticks(ys,[x[0] for x in pairs]);ax.set_xlabel('同步计时中位数（秒/批）');ax.set_title(p.parent.name+'：同模型同batch计算范围比较');ax.legend(fontsize=8)
            for y,row in enumerate(pairs):ax.text(max(row[1:3])*1.03,y,f'{row[3]:.2f}x',va='center',fontsize=9)
            ax.set_xlim(0,max(max(x[1:3]) for x in pairs)*1.24)
        body+=para('mobile batch8训练步的GPU收益在此控制条件下成立。server的freeze_at配置不等于当前HF实现实际冻结参数；须看表中requires_grad对应的可训练参数计数。若可训练数等于总参数数，说明参数均可训练，但不等于每个参数在每一步都有非零梯度。server286个与mobile582个有限梯度tensor是结构差异，不能据此推断冻结比例；也不能从server每epoch更短推断端到端公平速度优势。')
        body+=table(['模型探针','计算配置','CPU线程','预热','重复','CPU秒','MPS秒','该范围CPU/MPS','可训练参数','总参数'],benchrows)
        body+=image(save(fig,charts,'07-controlled-benchmark'),'同模型、同batch探针：比值只描述本图定义的计算范围，不比较Paddle与HF结构间速度；不用于解释精度差异。')
    section(parts,'5. 模型、框架、算子与迁移选择',body)

    body=para('以下保留每一阶段具体问题、根因证据、处理、验证及尚存限制。H15描述的是早期历史边界；新的完整HF网络探针和MPS训练进展见第5、8节。')
    for e in h['entries']:
        body+='<article><h3>'+esc(e['id']+' '+e['title'])+'</h3>'
        for label,key in [('问题','problem'),('根因/证据','cause_or_evidence'),('处理过程','fix_or_process'),('验证','verification'),('限制','limits')]:body+=para(label+'：'+e[key])
        body+='<div class="sources">'+''.join('<div class="path">'+esc(OCR/s)+'</div>' for s in e['sources'])+'</div></article>'
    review=read(goal/'reviews/mps-v1/report.json');fixed=read(goal/'reviews/mps-v1/fix-evidence.json')
    if review:
        body+='<h3>新增MPS独立审查：初始发现与后续修复</h3>'
        body+=para('初始审查发现3项Important和2项Minor，涉及未来恢复可靠性，不是当前训练数据被污染或当前17/22成绩失效的证据。旧产物及源码快照保留，不补写伪造历史状态。')
        for finding in review['findings']:
            body+='<article><h3>'+esc(finding['id']+' '+finding['title'])+'</h3>'
            for label,key in [('影响','impact'),('当时证据','evidence'),('修复要求','recommendation')]:body+=para(label+'：'+finding[key])
            body+=para('修复状态：'+('已纳入schema v2修复证据；最终MPS恢复探针见第11节。' if fixed and finding['id'] in fixed.get('findings_addressed',[]) else '待验证。'))+'</article>'
    if fixed:
        body+='<h3>修复合同及红绿回归证据</h3>'+para('fix-evidence是其生成时点快照，包含最终cv2合同元数据补丁前后证据。最新-source的MPS proof另以-final目录区分；不能用早期只CPU载入或旧proof代替最终恢复实测。跨进程MPS及CUDA仍不作bitwise承诺。')
        body+=table(['恢复合同字段','修复后的语义'],[[k,json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v] for k,v in fixed['schema'].items()])
        body+=table(['失败验证','失败现象','修复后验证','修复后结果'],[[x.get('red'),x.get('result'),x.get('green'),x.get('result_after')] for x in fixed['red_green_evidence']])
        body+=para('保留策略：'+fixed['artifact_preservation'])
    section(parts,'6. 全部历史问题、失败和修复记录',body)

    body=para('首次小batch BN运行统计漂移导致合成验证曾掉到0整串。只恢复首轮BN均值/方差的干预得到46/64；从预训练重新进行冻结统计暖启动得到60/64，而官方预训练为37/64。干预支持BN漂移解释，不能据此声称唯一根因或把合成成绩作为真实验证码成绩。')
    sm=h['synthetic_metrics'];fig,axs=plt.subplots(1,2,figsize=(10,3.4));keys=list(sm);xs=['官方预训练','恢复BN诊断','冻结BN暖启动'];axs[0].bar(xs,[sm[k]['exact']/64 for k in keys],color=['#6e8299','#c18b4d','#2f8d79']);axs[0].set_ylim(0,1);axs[0].set_ylabel('整串准确率 / 64');axs[1].bar(xs,[sm[k]['cer'] for k in keys],color=['#6e8299','#c18b4d','#2f8d79']);axs[1].set_ylabel('CER');body+=image(save(fig,charts,'03-bn-diagnosis'),'图3：同一64张合成验证。恢复BN是诊断产物，不是部署候选。')
    runs=[('compatibility-smoke',PROJECT/'runs/compatibility-smoke/train.log'),('frozen-bn-warmup',PROJECT/'runs/frozen-bn-warmup/train.log'),('real-raw-3epoch-v1',Path('/path/to/captcha-assets/real-20261201/runs/real-raw-3epoch-v1/train.log'))]
    for name,path in runs:
        rows=paddle_curve(path)
        if not rows:continue
        fig,axs=plt.subplots(1,2,figsize=(10.5,3.6));steps=[r[1] for r in rows]
        for idx,label in [(3,'CTC'),(4,'NRTR'),(5,'总loss')]:axs[0].plot(steps,[r[idx] for r in rows],label=label,linewidth=1.3)
        axs[0].set_xlabel('global step');axs[0].set_ylabel('日志记录损失');axs[0].legend();axs[1].plot(steps,[r[2] for r in rows]);axs[1].set_xlabel('global step');axs[1].set_ylabel('日志显示学习率');body+=image(save(fig,charts,'04-'+name),name+'：完整可解析训练日志曲线；日志显示精度可能把很小LR四舍五入为0，不能据此单独判定停止更新。')
    body+=para('真实Paddle训练3epoch共186步，batch4、起始LR1e-5。checkpoint按val完整串accepted exact优先、CER次优排序；选择history/000005。9次保存均保留权重、Adam和训练状态，6组不同权重参与评分；重复内容快照仍是不同保存事件。')
    rows=[]
    for c in h['real_run']['checkpoint_selection']['candidates']:
        f=c['metrics']['full'];rows.append([c['checkpoint'],f['accepted_exact'],f['cer'],c['sha256']])
    body+=table(['候选完整路径','val完整串/22','CER','SHA256'],rows)
    body+=table(['集合/阶段','任务','整串命中','准确率','CER','strict','弃权'],[[n,k,*metric(read(PROJECT/f'reports/real-20261201/{n}/metrics.json')[k])] for n in ['baseline-official-val','baseline-warmup-val','after-val','before-test','after-test'] for k in ['full','target']])
    body+=para('before-test/after-test仅是已曝光的历史参考。参数锁定前未用test标签选择checkpoint的历史过程，与今天该集合已经被阅读的状态不同。不得用后来反复调参产生的参考分数冒充全新盲测。')
    section(parts,'7. Paddle合成与真实训练：全部曲线及checkpoint',body)

    body=para('新MPS训练仅对完成标记summary.json与exit-code=0均存在的run展示成绩。进行中的run可以列为待完成，不展示阶段性最佳值，以免将未锁定结果提前解释为最终收益。')
    if synthetic_data:
        body+='<h3>原项目风格合成数据：独立阶段</h3>'+para('以下为数据制作阶段的验收原文；“未训练”描述生成数据时点，后续模型训练状态由本报告运行完成标记另行判断。')+''.join(para(p) for p in text(goal/'synthetic-original-v1/REPORT.txt').split('\n\n') if p.strip())
        body+=table(['完整性字段','验收记录'],[[k,json.dumps(v,ensure_ascii=False)] for k,v in synthetic_data.items() if k not in ['source_hashes','allocations']])
        body+=table(['集合','分配与覆盖'],[[k,json.dumps(v,ensure_ascii=False)] for k,v in synthetic_data['allocations'].items()])
        body+=table(['原始资源','完整路径','SHA256'],[[k,v['path'],v['sha256']] for k,v in synthetic_data['source_hashes'].items()])
        body+=image(goal/'synthetic-original-v1/contact-sheet.png','原生成器风格合成预览：不是新的真实验证码，不证明真实准确率提高。')
        body+=para('阶段合同：官方server权重先合成暖启动，随后只加载选中模型权重对真实247/22微调，建立fresh Adam；这是显式warm-start，不是exact resume。data_kind=synthetic的验证分母从JSON读取，单列显示。')
    for r in complete:
        name=r['path'].name;history=r['history'];kind='合成验证' if r['config'].get('data_kind')=='synthetic' else '真实开发验证';n=history[0]['full']['samples'] if history else '?';body+='<h3>'+esc(name+' ['+kind+f' n={n}]')+'</h3>'+payload({'summary':r['summary'],'config':r['config'],'best_checkpoint':r['best'].get('checkpoint'),'selection_split':r['best'].get('selection_split')})
        if not history:continue
        ep=[x['epoch'] for x in history];fig,axs=plt.subplots(2,2,figsize=(10.5,7))
        axs[0,0].plot(ep,[x['mean_ctc_loss'] for x in history],marker='o',ms=3);axs[0,0].set_ylabel('平均CTC训练loss')
        for key,label in [('full','完整文字'),('target','旧HSV颜色答案')]:axs[0,1].plot(ep,[x[key]['accepted_exact']/x[key]['samples'] for x in history],marker='o',ms=3,label=label)
        axs[0,1].set_ylim(0,1);axs[0,1].set_ylabel(kind+f'整串准确率 / {n}');axs[0,1].legend(fontsize=8)
        for key,label in [('full','完整文字'),('target','旧HSV颜色答案')]:axs[1,0].plot(ep,[x[key]['cer'] for x in history],label=label)
        axs[1,0].set_ylabel('val CER');axs[1,0].legend(fontsize=8);axs[1,1].plot(ep,[x['learning_rate'] for x in history]);axs[1,1].set_ylabel('记录学习率')
        for ax in axs.flat:ax.set_xlabel('epoch');ax.axvline(r['summary']['best_epoch'],color='#b96d47',linestyle='--',alpha=.7)
        body+=image(save(fig,charts,'05-'+name),'训练与验证全曲线。虚线为按完整文字验证指标选择的epoch；目标颜色分数不参与checkpoint选定。')
        body+=table(['epoch','训练CTC loss','梯度裁剪前最大范数','LR',f'完整串/{n}','完整CER',f'旧HSV/{n}','旧HSV CER','秒'],[[x['epoch'],f"{x['mean_ctc_loss']:.6f}",f"{x['max_grad_norm']:.3f}",f"{x['learning_rate']:.7g}",x['full']['accepted_exact'],f"{x['full']['cer']:.6f}",x['target']['accepted_exact'],f"{x['target']['cer']:.6f}",f"{x['seconds']:.3f}"] for x in history])
        body+=para('工件目录：'+str(r['path'])+'；每epoch的.pt与.pt.sha256均保留。完成标记只说明该run训练结束，不自动证明resume功能已经审查通过。')
        checksumrows=[]
        for ck in sorted(r['path'].glob('epoch-*.pt.sha256')):
            checksumrows.append([str(ck.with_suffix('')),text(ck).strip()])
        body+='<h3>全部epoch checkpoint校验记录</h3>'+table(['权重完整路径','归档SHA256记录'],checksumrows)
    if not complete:body+=para('没有满足完成标记的MPS run，稍后重跑生成器补充。')
    section(parts,'8. 新MPS微调：已完成实验、曲线与完整工件',body)

    body=para('指定颜色任务包含两层错误：全文识别会错字漏字，颜色过滤又可能丢失细笔画、混入黑描边或截断字符。实验先保留旧HSV作为基线，再比较二值、膨胀、去描边、前景过滤、暗色视图、多视图投票、边缘padding与CTC字符位置定位。所有失败视图也保留，不能只列最佳分数。')
    views=colors.get('views',{});rows=[]
    for name,m in views.items():rows.append([name,m['train']['exact'],m['val']['exact'],m['val']['cer']])
    for name,m in colors.get('padding',{}).items():rows.append(['padding '+name,m['train']['exact'],m['val']['exact'],m['val']['cer']])
    for name,key in [('多视图','multiview'),('定位＋HSV融合','train_and_val_fusion')]:
        if colors.get(key):m=colors[key];rows.append([name,m['train']['exact'],m['val']['exact'],m['val']['cer']])
    body+=table(['Paddle颜色方案','train命中/247（拟合诊断）','val命中/22','val CER'],rows)
    if rows:
        fig,ax=plt.subplots(figsize=(10,4.7));ax.barh([r[0] for r in rows],[r[2] for r in rows],color='#3f8d87');ax.set_xlim(0,22);ax.set_xlabel('val目标颜色整串命中 / 22');body+=image(save(fig,charts,'06-color-ablation'),'颜色消融：同一Paddle权重、多种处理，反复开发选择存在验证集适配风险。')
    body+=para('位置定位先把CTC非blank跨度映射到原图字符中心，在局部窗口内统计颜色像素；radius、offset、fraction和saturation决定局部采样。随后用“掩膜识别置信度－定位全文置信度”的差值与目标颜色门限比较，选择旧HSV或定位结果。置信差不是校准后的正确概率。参数搜索只用train，但多个算法已经在val反复查看，因此val仍是开发集。')
    for name,g,path in generic:
        body+='<h3>'+esc(name+'：通用颜色后处理')+'</h3>'+payload(g['selected_config'])
        rows=[]
        for split in ['train','val']:
            for label,m in [('完整文字',g['baselines'][split]['full_text']),('旧HSV目标',g['baselines'][split]['original_hsv_target']),('仅字符位置颜色',g['localized_only'][split]),('颜色门控融合',g['fusion'][split])]:rows.append([split,label,*metric(m)])
        body+=table(['集合','方案','整串命中','准确率','CER','strict','弃权'],rows)
        body+=para('train已用于模型拟合和颜色校准，不是独立泛化证据；val结果仍按原冻结标签计算，未经确认的颜色标注不自动修正。全文任务CER分母为全文字符，颜色任务分母为目标字符，两者不能直接比较大小。')
        c=g['fusion']['val']['by_color'];body+=table(['目标颜色','val图数','融合命中'],[[k,m['n'],m['exact']] for k,m in c.items()])
    body+='<h3>统一CLI业务候选汇总</h3>'+para('以下所有候选都按同一非空且CLI接受口径复核。颜色参数只在train247拟合，候选预选和最终选择依据独立披露；val22被反复用于开发，不能把排名视作独立盲测。以非空accepted exact优先，再看目标CER；全文CER仅作进一步同分辅助。')
    if business_candidates:
        body+=table(['候选','epoch','业务主指标','准确率','目标CER','raw string exact','nonempty string exact','空预测','空真值','needs_review'],[[c['name'],c.get('epoch'),*business_metric(c['target'])] for c in business_candidates])
        body+=table(['候选','全文exact','全文CER','checkpoint完整路径','SHA256','汇总来源'],[[c['name'],c['full'].get('exact',c['full'].get('accepted_exact')),c['full'].get('cer'),c.get('source_checkpoint'),c.get('source_checkpoint_sha256'),c['report_path']] for c in business_candidates])
        body+=para('合成暖启动后真实微调即使降低全文CER，若目标答案accepted exact未增加且目标CER更差，就不能声称业务优于fresh server。表中完整保留未获收益的候选。最后低LR消融沿用合成起点、batch与早停规则，仅降低学习率；选择严格先比较业务整串命中，再比较目标CER。最终低LR候选命中较高而目标CER未必最低，两者如实并列，不再做参数搜索。')
    else:body+=para('统一CLI业务rollup尚未提供，等待已完成候选统计。')
    body+='<h3>锁定后一次历史59参考评估</h3>'
    if not references:body+=para('尚未接入锁定后的历史参考汇总。生成器不会自动搜索或读取新59逐图预测。后续通过--historical-reference显式提供locked_before_reference=true的聚合报告；参考分数不参与修改候选或颜色参数。')
    for path,ref in references:
        body+=para('历史参考来源：'+str(path)+'。该59图此前已曝光，只能作为历史参考，不能称新盲测；候选锁定在查看本次参考结果之前。')
        if ref.get('selection'):body+=payload(ref['selection'])
        for model in ref.get('models',[]):
            body+='<h3>'+esc(model['name']+'：历史参考聚合')+'</h3>'
            rows=[]
            for task,m in model.get('metrics',{}).items():rows.append([task,*reference_metric(m)])
            body+=table(['任务','非空accepted exact','准确率','CER','string exact','nonempty string exact','空预测','空真值','needs_review'],rows)
            groups=grouped_metrics(model.get('groups',{}))
            if groups:body+=table(['显式分组/任务','非空accepted exact','准确率','CER','string exact','nonempty string exact','空预测','空真值','needs_review'],[[name,*reference_metric(m)] for name,m in groups])
        body+=para('分组样本较小；仅展示聚合报告明确提供的颜色、中文/英数、长度、空真值等切分，不从预测文件补算。原始string exact作为附列保留，不替代非空accepted主指标。')
        body+=para('本参考集各目标真值均非空，因此聚合记录中的accepted_exact与非空accepted exact等价；报告保留原字段并明确这一等价前提。')
    if paired:
        body+='<h3>与旧Paddle的逐图成对变化</h3>'+table(['任务','旧Paddle命中','锁定新模型命中','旧CER','新CER','改善','回退','共同正确','共同错误'],[[task,f"{m['before']['accepted_exact']}/59",f"{m['after']['accepted_exact']}/59",m['before']['cer'],m['after']['cer'],m['paired_counts']['improved'],m['paired_counts']['regressed'],m['paired_counts']['both_correct'],m['paired_counts']['both_wrong']] for task,m in paired.items()])
        body+=para('这是同一批已曝光参考图上的配对对比，模型总体提高但存在退步，不能声称每张图或所有类别都改善。没有用这些回退样本再次调参。')
        fig,axs=plt.subplots(1,2,figsize=(11,3.8))
        for ax,(task,m) in zip(axs,paired.items()):
            labels=['改善','回退','共同正确','共同错误'];values=[m['paired_counts'][k] for k in ['improved','regressed','both_correct','both_wrong']];ax.bar(labels,values,color=['#328b78','#c16c59','#6d88a0','#a4a6ad']);ax.set_title('完整文字' if task=='full' else '指定颜色业务答案');ax.set_ylabel('成对图数 / 59')
            for x,v in enumerate(values):ax.text(x,v+.25,str(v),ha='center')
        body+=image(save(fig,charts,'08-paired-reference'),'历史参考成对对比：目标改善23、回退1；完整文字改善25、回退2。不是新的盲测。')
    section(parts,'9. 颜色算法：全量尝试、失败视图与训练集校准',body)

    proposed=read(goal/'label-review/proposed-corrections.json',[])
    body=para('三条颜色记录目前仍是awaiting_user_review。下表只呈现疑点与建议，不代表确认真值；本轮训练标签、评分标签和历史结果保持冻结。必须由用户确认后再追加标签版本，并重新注明评分版本，不能为了提升指标偷偷改答案。')
    body+=table(['样本ID','文字','目标颜色','原答案','疑似建议答案','状态'],[[p['id'],p['text'],p['target_color'],p['old_answer'],p['proposed_answer'],p['status']] for p in proposed])
    for p in proposed:body+=image(goal/'label-review'/(p['id']+'.png'),'待人工确认颜色疑点：'+p['text']+'；原答案“'+p['old_answer']+'”，建议“'+p['proposed_answer']+'”仅供复核。')
    body+=para('错误来源需拆分为字形识别、CTC对齐位置、颜色阈值/描边、模型空输出弃权、人工标注疑点和数据覆盖不足。没有黄色验证图时，即使train黄色6/6也仅说明训练拟合，不能证明真实黄色能力。')
    if error_analysis:
        body+='<h3>锁定模型的16条历史参考失败</h3>'+para('本分析仅解释锁定后的缓存与图件，不执行新推理、不搜索颜色配置、不重选候选、不修改标签。')
        summary=error_analysis['summary'];body+=table(['失败分析字段','结果'],[[k,json.dumps(v,ensure_ascii=False)] for k,v in summary.items()])
        body+=para('互斥主因是字形替换8条、漏字6条、选中HSV视图插入或背景污染2条；副定位问题2条与主因重叠，不能再加到16上。三条空预测均漏掉真实非空目标，不是真空答案。没有确证人工误标，阜/卓一条仅待复核；不能因模型不一致就改标签。三条未选中的HSV备选恰好正确只作解释，不据此回调门控。')
        body+=table(['编号/ID前缀','颜色/真值→输出','选择视图/状态','主要证据','次要证据与不确定性'],[[str(c['case_number'])+' / '+c['id'][:12],c['target_color']+' / '+c['truth']+' → '+c['answer'],c['selected_view']+' / '+c['status'],c['primary_category']+'：'+c['primary_detail'],c['secondary_detail']+' '+c['uncertainty']] for c in error_analysis['cases']])
        read(error_root/'verification.json');text(error_root/'REPORT.txt')
        for number in range(1,5):body+=image(error_root/f'final-readable/contact-page-{number:02d}.png',f'历史参考失败详解，第{number}/4页；每页4条，保留原图、真实标签、全文/目标输出及解释。','casepage')
    section(parts,'10. 标注疑点、典型限制与未解决问题',body)

    body=para('复现必须保留原始文件、冻结manifest、追加人工标签历史、字表顺序、数据身份指纹、官方源码commit或HF revision、每次checkpoint及Adam状态。先按父图划分再生成颜色视图，并检查跨集合相同像素。禁止按衍生文件随机分割。')
    if latest_policy:body+='<h3>当前选择政策（查看历史参考前锁定）</h3>'+payload(latest_policy)
    if selection_lock:
        body+='<h3>最终选择锁与搜索次数披露</h3>'+table(['锁定字段','记录'],[['完整路径',str(args.selection_lock)],['SHA256',lock_sha],['sidecar一致',bool(lock_sidecar) and lock_sidecar[0]==lock_sha],['锁定UTC',selection_lock.get('locked_utc')],['选中variant',selection_lock['selected_variant']],['已冻结候选数',len(selection_lock['variants'])],['已登记输入hash数',len(selection_lock.get('input_files',[]))],['不是全新盲测',selection_lock.get('historical_reference_is_fresh_blind_test') is False]])
        body+=payload(selection_lock.get('search_disclosure',{}))
        body+=table(['冻结候选','业务accepted','目标CER','全文exact','全文CER'],[[x['id'],x['accepted'],x['target_cer'],x['full_exact'],x['full_cer']] for x in selection_lock.get('ranking',[])])
        body+=para('选择锁在读取本次历史59结果之前写入，模型、颜色配置、代码、数据与候选清单均记录hash。历史参考结果不会重选胜者，不再扩展候选或调整阈值。')
    body+='<h3>最终HF推理包与训练checkpoint边界</h3>'+para('推理包路径：'+str(bundle))
    if bundle_verification:
        checks=bundle_verification.get('validation_predictions',[])
        brief={k:v for k,v in bundle_verification.items() if k!='validation_predictions'}
        brief['validation_rows_recorded']=len(checks)
        brief['all_exported_prediction_equal']=bool(checks) and all(x.get('exported_prediction_equal') for x in checks)
        brief['all_cached_batch_prediction_equal']=bool(checks) and all(x.get('cached_batch_prediction_equal') for x in checks)
        body+=payload(brief)
        body+=para('该HF/safetensors包用于独立推理。验证包括原PT模型与导出模型状态逐tensor一致，以及22张验证图的原PT/导出/cache预测一致；这验证导出等价，不是额外独立准确率样本。训练Adam仍在原始版本化PT checkpoint，推理包不是Adam转换或exact resume产物。')
    else:body+=para('推理包一致性报告尚未接入；不提前声明导出验证通过。')
    if bundle_provenance:body+=payload({k:v for k,v in bundle_provenance.items() if k!='variant'})
    if bundle_manifest:body+=table(['推理包相对文件','字节数','SHA256'],[[x['path'],x['bytes'],x['sha256']] for x in bundle_manifest])
    if final_verifications:
        body+='<h3>最终测试、工件与备份汇总</h3>'
        for path,obj in final_verifications:
            body+=para('证据：'+str(path))
            if isinstance(obj,dict):
                body+=table(['字段','汇总'],[[k,json.dumps(compact_record(v),ensure_ascii=False)] for k,v in obj.items()])
            else:body+=para(f'聚合记录共{len(obj)}项；详见来源文件。')
    repair=read(goal/'packaging-repair-v2.json')
    if repair:
        body+='<h3>新增打包问题：可选checkpoint路径漏依赖与v2修复</h3>'+para('v1独立默认HF路径可运行，但可选--checkpoint路径会导入漏打包的mps_resume.py。此问题影响包内可选入口，不是模型权重、最终选择或历史参考结果改变。v1已登记为不可变资产，原包与锁定旧exporter保持原样。新mps_export_bundle_v2.py补依赖生成v2，默认HF和可选checkpoint两种独立CPU CLI均exit0，与MPS示例一致；22张原PT/HF/cache和544个模型tensor再验一致。没有重训或重选。')
        body+=table(['修复证据字段','记录'],[[k,v] for k,v in repair.items()])
    archived_roots=read(goal/'history-root-documents/manifest.json',[])
    if archived_roots:
        body+='<h3>父目录研究文档的归档遗漏修复</h3>'+para('原备份的四个originals目录未覆盖父目录1.md至7.md。已将七份原文复制到工程内history-root-documents，保留manifest并逐份核对历史source_index SHA，原文件没有修改。归档内容不再只有不可迁移的绝对路径。')
        body+=table(['原路径','项目内归档','SHA256','与历史索引相符'],[[x['original'],str(PROJECT/x['archive']),x['sha256'],x['matches_history_index']] for x in archived_roots])
    body+=payload({'报告生成命令':str(PROJECT/'.venv/bin/python')+' '+shlex.join([str(Path(__file__).resolve()),*sys.argv[1:]]),'报告生成工作目录':str(Path.cwd()),'打印脚本':str(PROJECT/'output/playwright/print-report.js'),'打印步骤':'在127.0.0.1:8769提供reports/accuracy-goal目录；用独立Playwright CLI会话open该HTML，再run-code --filename='+str(PROJECT/'output/playwright/print-report.js'),'仅报告所需运行时':'Python + matplotlib；无torch/Paddle模型导入，无GPU调用','源码位置':str(PROJECT/'scripts'),'Paddle复现实验':str(Path('/path/to/captcha-assets/real-20261201/runs/real-raw-3epoch-v1/config.yml')),'MPS训练复现':'读取各已完成run的config.json、invocation.json、dataset-identity.json和固定HF模型目录；使用新run名，勿覆盖旧文件','颜色复现':str(PROJECT/'scripts/color_experiments_generic.py'),'外盘快照索引':str(PROJECT/'reports/latest-backup.json')})
    body+=para('历史Paddle同数据续训校验像素/标签/字表身份，完整恢复checkpoint三件套；已结束余弦周期须显式重启学习率并保留Adam矩。新MPS的独立修复、跨环境回归与最终同设备恢复证据已分别列示；旧Paddle两步证明与新实现的验证分开保留。')
    if any(run.name.endswith('-final') for run,_ in engineering_probes):engineering_probes=[(run,p) for run,p in engineering_probes if run.name.endswith('-final')]
    for run,probe in engineering_probes:
        body+='<h3>'+esc(run.name+'：同进程同设备恢复探针')+'</h3>'+payload(probe)
        body+=para('此项是恢复机制的工程验证，不是准确率训练run，不纳入模型成绩柱图。最终探针重新构建model和Adam后，下一步与不中断分支的模型及Adam状态bitwise一致，MPS RNG往返一致，BN统计未变，主干及分类头有非零梯度。恢复修复已在此有限范围验证；跨进程GPU确定性与MPS到CUDA接续仍未硬件实测。新数据阶段warm-start与同数据resume有不同合同，不能混称。')
    body+=para('外盘run必须登记并纳入备份，复制前后检查三件套与SHA256。旧11月30日handoff只是当时快照，不包含后来的新MPS产物。服务器CUDA/四卡NCCL仍须实际验证。最终评估应先锁定模型与颜色配置，再评估历史59参考并明确其已曝光；若要独立泛化结论，需要新的、未参与开发且按颜色和字符覆盖设计的冻结评估集。')
    body+=para('本PDF稳定后才执行最终整包备份，因此本报告不提前声明最终备份已成功。实际最新快照、完成状态和归档完整性以reports/latest-backup.json以及归档根manifest为准；此前verified快照只证明当时内容。首版HTML/PDF已保存在reports/accuracy-goal/history/初版快照。')
    section(parts,'11. 复现、保存、备份与后续实验',body)

    body=para('以下索引记录本次生成读取的文件及SHA256。原历史索引还保存79个来源的读取版本；本HTML图片均base64内嵌，离线分享无需图片目录。完整路径帮助定位工件，但分享给其他机器时路径可能不可访问。')
    body+='<h3>历史全部9次Paddle保存事件</h3>'+table(['修订','完整目录','文件清单'],[[x['revision'],x['path'],', '.join(x['files'])] for x in h['real_run']['all_nine_checkpoint_revisions']])
    body+='<h3>历史资料来源</h3>'+table(['源路径','历史读取SHA256'],[[x['path'],x['sha256']] for x in h['source_index']])
    for r in complete:
        for name in ['invocation.json','dataset-identity.json']:
            q=read(r['path']/name)
            if q:body+='<h3>'+esc(r['path'].name+' / '+name)+'</h3>'+payload(q)
    body+='<h3>本次报告源文件索引</h3>'+table(['完整路径','SHA256'],sorted(SOURCES.items()))
    section(parts,'12. 完整工件与来源索引',body)
    css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#eef1f5;color:#1d2939;font:16px/1.8 -apple-system,BlinkMacSystemFont,"PingFang SC","Heiti SC",sans-serif}main{max-width:1180px;margin:auto;padding:36px 46px 90px;background:white}header{padding:24px 0 30px;border-bottom:4px solid #225d62}h1{font-size:34px;line-height:1.4}h2{font-size:25px;margin:50px 0 20px;border-left:5px solid #2a7b79;padding-left:15px}h3{font-size:19px;margin-top:30px}p{margin:14px 0}.notice{background:#fff3da;border-left:4px solid #c58a30;padding:16px}nav{columns:2;gap:30px;padding:25px 0}nav a{display:block;color:#245c68;text-decoration:none;padding:4px 0}table{border-collapse:collapse;width:100%;font-size:13px;margin:18px 0}th{background:#e9f1f2;color:#234a54;text-align:left}td,th{border:1px solid #d4dee3;padding:9px 11px;vertical-align:top;overflow-wrap:anywhere}tr:nth-child(even){background:#f7f9fa}.scroll{overflow-x:auto}figure{margin:24px 0;padding:14px;border:1px solid #dbe2e6;background:#fff}figure img{display:block;width:100%;height:auto}figcaption{font-size:13px;color:#536374;margin-top:12px}.path{font:11px/1.6 ui-monospace,monospace;overflow-wrap:anywhere;color:#647185}.sources{padding:10px 14px;background:#f5f7f8}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.6 ui-monospace,monospace;background:#f3f6f7;padding:18px}article{padding-bottom:15px;border-bottom:1px solid #dfe5e8}.meta{color:#607285;font-size:14px}@media print{@page{size:A4;margin:17mm}@page caseLandscape{size:A4 landscape;margin:10mm}figure.casepage{page:caseLandscape;break-before:page;break-after:page;margin:0;padding:3px}figure.casepage img{max-height:150mm;object-fit:contain}figure.casepage figcaption{font-size:9px;line-height:1.3;margin-top:4px}figure.casepage .path{font-size:8px;line-height:1.2}body{background:white;font-size:10pt;line-height:1.65}main{max-width:none;padding:0}h1{font-size:24pt}h2{font-size:16pt;break-before:page}h3{font-size:12pt;break-after:avoid}table{font-size:7.5pt;table-layout:fixed}th,td{padding:5px}thead{display:table-header-group}tr{break-inside:avoid}article{break-inside:avoid}figure{break-inside:avoid;padding:5px}figure img{max-height:205mm;object-fit:contain}.scroll{overflow:visible}nav{columns:1}pre{font-size:8pt}a{color:inherit;text-decoration:none}}'''
    stamp=datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec='seconds')
    output='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>验证码识别：完整实验报告</title><style>'+css+'</style></head><body><main><header><div class="meta">持续更新的实验记录 · '+esc(stamp)+'</div><h1>验证码识别：完整实验报告</h1><p>从离线引擎比较、数据治理与失败诊断，到本地Paddle微调、MPS训练与颜色答案融合</p><div class="meta">报告只展示已完成run；运行中实验与待确认标签明确列示。所有图件已内嵌，可离线分享和打印。</div></header><nav>'+''.join('<a href="#'+k+'">'+esc(t)+'</a>' for k,t,_ in parts)+'</nav>'+''.join(p[2] for p in parts)+'</main></body></html>'
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(output)
    print(json.dumps({'html':str(args.output),'bytes':len(output.encode()),'charts':len(list(charts.glob('*.png'))),'completed_runs':[r['path'].name for r in complete],'pending_runs':pending,'sources_read':len(SOURCES),'gpu_execution':False,'unlocked_test_predictions_read':False,'historical_reference_aggregate_inputs':[str(p) for p,_ in references],'post_lock_case_evidence_read':bool(error_analysis)},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
