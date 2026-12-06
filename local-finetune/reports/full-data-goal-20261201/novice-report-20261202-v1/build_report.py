"""Build a local, self-contained reading report; never train or contact websites."""
from pathlib import Path
import datetime
import hashlib
import html
import json
import math
import os
import re
from urllib.parse import quote, urlsplit, unquote
from html.parser import HTMLParser

HERE = Path(__file__).resolve().parent

class Text(HTMLParser):
    def __init__(self):
        super().__init__(); self.rows=[]
    def handle_data(self, value): self.rows.append(value)
    def handle_starttag(self, tag, attrs):
        if tag in {'p','h1','h2','h3','li','tr','div','section','pre'}: self.rows.append('\n')
        if tag in {'td','th'}: self.rows.append(' | ')
    def handle_endtag(self, tag):
        if tag in {'p','h1','h2','h3','li','tr','section','pre'}: self.rows.append('\n')

def plain(markup):
    parser=Text();parser.feed(markup);return ''.join(parser.rows)

def link(path, label):
    return '<a href="'+quote(os.path.relpath(path,HERE),safe='/')+'">'+html.escape(label)+'</a>'

def wilson(k,n,z=1.959963984540054):
    p=k/n;den=1+z*z/n;middle=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return middle-half,middle+half

def main():
    snapshot=json.loads((HERE/'current-inventory.json').read_text())
    experiment=json.loads((HERE/'parts/experiments-evidence.json').read_text())
    stamp=datetime.datetime.fromisoformat(snapshot['utc']).astimezone(datetime.timezone(datetime.timedelta(hours=8)))
    chunks=[(HERE/'parts'/f).read_text() for f in ['overview.html','manual.html','experiments.html','appendix.html']]
    body='\n'.join(chunks)
    stats='<table><thead><tr><th>演示分数</th><th>点估计</th><th>Wilson双侧95%区间</th><th>解读</th></tr></thead><tbody>'
    for k,n,note in [(30,30,'样本太少，全对仍不能支持稳定95%'),(102,111,'当前VAL的数值演示；反复选模，不作独立泛化区间'),(190,200,'95%点估计的独立测试示例'),(285,300,'增加样本缩小不确定性，但下界仍低于95%'),(490,500,'较高点估计加较多独立样本的示例')]:
        lo,hi=wilson(k,n);stats+=f'<tr><td>{k}/{n}</td><td>{k/n:.2%}</td><td>{lo:.2%} 至 {hi:.2%}</td><td>{note}</td></tr>'
    stats+='</tbody></table>'
    body=body.replace('<div id="wilson-table"></div>',stats)
    inv='<h3>附录定位表：已登记的全部run</h3><p>这是一份轻量文件定位快照，不是重新载入模型的评测，也不是新做的全文件备份。配置准备/恢复探针与正式训练分开；PT数量含初始化，不能当完成epoch数。</p>'
    inv+='<table><thead><tr><th>run定位</th><th>PT/Paddle文件</th><th>已提交epoch指标</th><th>状态</th></tr></thead><tbody>'
    for row in snapshot['runs']:
        summary=row.get('summary.json');state='完成'+str(summary['completed_epochs'])+'轮' if summary else ('配置/探针，未作正式训练宣称' if not row['committed_epoch_metric_files'] else '有检查点；无正常完成summary')
        if row['name']=='v6-real-mask-best-then-balanced12000-replay-lr3e5-v1':state='按用户要求中断，2轮完成；不自动重启'
        inv+=f'<tr><td>{link(row["path"],row["name"])}</td><td>{row["pt_checkpoints"]} / {row["paddle_checkpoints"]}</td><td>{row["committed_epoch_metric_files"]}</td><td>{state}</td></tr>'
    inv+='</tbody></table><h3>已登记的模型、数据和研究资产</h3><p>各资产清单有原先SHA合同；本次定位快照只核对路径存在与登记元数据。不同数据版本、缓存、子集和衍生集会重叠，以下文件数与字节数不能相加当唯一训练图片数。新采集live目录仍会增长，不混称不可变资产。</p>'
    inv+='<table><thead><tr><th>资产索引</th><th>类别</th><th>登记文件数</th><th>登记体积MiB</th></tr></thead><tbody>'
    for row in snapshot['assets']:
        inv+=f'<tr><td>{link(row["pointer"],row["name"])}</td><td>{html.escape(row["kind"])}</td><td>{row["files"]}</td><td>{row["bytes"]/1024**2:.2f}</td></tr>'
    inv+='</tbody></table><p>完整轻量快照：<a href="current-inventory.json">current-inventory.json</a>；实验结构化账本：<a href="parts/experiments-evidence.json">experiments-evidence.json</a>。它们保留可供程序核对的字段。</p>'
    body=body.replace('<div id="inventory-tables"></div>',inv)
    # Assign anchors to every heading, including long experiment tables.
    headings=[];serial=0
    def heading(match):
        nonlocal serial
        level,attrs,text=match.groups();serial+=1
        found=re.search(r'\bid="([^"]+)"',attrs)
        anchor=found.group(1) if found else f'chapter-{serial:02d}'
        if not found:attrs+=' id="'+anchor+'"'
        headings.append((level,anchor,plain(text).strip()))
        return f'<h{level}{attrs}>{text}</h{level}>'
    body=re.sub(r'<h([23])([^>]*)>(.*?)</h\1>',heading,body,flags=re.S)
    toc=''.join(f'<li class="level-{level}"><a href="#{html.escape(anchor)}">{html.escape(title)}</a></li>' for level,anchor,title in headings)
    progress=snapshot['night_progress']
    live=f'<section id="live-snapshot"><h2>时间点快照：{stamp:%Y-%m-%d %H:%M} 北京时间</h2><p>本次00:58启动的采集新增{progress["new_images"]}张、已计生成请求{progress["generation_requests"]}次；live合并队列共{progress["total_images"]}张。采集当时状态为{html.escape(progress["phase"])}，截止08:00。页面人工记录条数{snapshot["ui_counts"]["annotation_entries"]}，包含不同审核状态；此处没有把这个条数冒称新独立测试集成绩。后面仍可能增加，报告不是实时仪表盘。</p><p>核验：训练PID已退出，采集进程和8767服务仍在，最后一次闭环评分已验证102/111；之后无新训练。当前库存文件中记录的是这个时间点的数据。</p></section>'
    # A small inline chart explains metric differences without external media.
    bars=''
    for i,(label,k,color) in enumerate([('V5全文整串',96,'#476b91'),('V5最终答案',102,'#087f72'),('V6停止前E1最终答案',102,'#c48a28'),('要求95%点估计至少',106,'#657485')]):
        y=26+i*42;bars+=f'<text x="0" y="{y+15}" font-size="13">{label}</text><rect x="196" y="{y}" width="{k/111*430:.2f}" height="24" rx="4" fill="{color}"/><text x="{196+k/111*430+7:.2f}" y="{y+17}" font-size="13">{k}/111</text>'
    chart='<figure><svg role="img" aria-label="全文、最终答案与95%点估计门槛比较" viewBox="0 0 720 205" xmlns="http://www.w3.org/2000/svg">'+bars+'</svg><figcaption>同为111张；全文与最终答案是不同指标。106/111只是95%点估计门槛，不是泛化保证。</figcaption></figure>'
    introduction=f'''<header><p class="eyebrow">本地实验复盘 · 从零学习手册 · 采集后续方案</p><h1>税务发票查验验证码<br>微调全过程与新手操作报告</h1><p class="subtitle">从你已审核的真实图片，到Mac GPU训练、颜色答案、失败排查与独立测试。所有试验保留，所有结论标注边界。</p><p>版本 v1 · {stamp:%Y年%m月%d日 %H:%M} 北京时间 · 本地私有文档</p></header><div class="cards"><div><b>102 / 111</b><span>保留模型最终答案</span></div><div><b>训练已停止</b><span>新数据就绪前不再追加</span></div><div><b>60-90秒</b><span>夜间普通采集间隔</span></div></div><nav id="contents"><h2>阅读目录</h2><p>点击章节跳转；Ctrl/Command+F搜索关键词。可直接打印或阅读同目录PDF；证据链接需项目及SSD路径仍存在。</p><ol>{toc}</ol></nav>'''
    css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;color:#202e3c;background:#eef2f5;font:16px/1.85 -apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif}main{max-width:1160px;margin:30px auto;background:white;padding:52px 64px;box-shadow:0 8px 40px #2030400c}header{padding:16px 0 30px;border-bottom:4px solid #087f72}h1{font-size:40px;line-height:1.35;letter-spacing:-1px;margin:12px 0 22px;color:#17354b}h2{font-size:25px;line-height:1.5;color:#17354b;margin:46px 0 22px;padding-top:8px;border-bottom:1px solid #dbe5eb;padding-bottom:10px}h3{font-size:19px;line-height:1.65;color:#216b71;margin:30px 0 14px}p{margin:12px 0}.eyebrow{font-weight:650;color:#087f72;letter-spacing:2px;font-size:13px}.subtitle{max-width:780px;color:#506374}a{color:#1268a0;text-decoration:none;overflow-wrap:anywhere}a:hover{text-decoration:underline}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:24px 0}.cards div{border:1px solid #dbe5eb;background:#f6f9fb;border-radius:8px;padding:17px}.cards b{font-size:25px;display:block;color:#087f72}.cards span{font-size:13px;color:#506374}nav{background:#f6f9fb;padding:14px 26px 24px;margin:28px 0}nav h2{margin-top:8px}nav ol{list-style:none;padding:0}nav li.level-2{font-weight:650;margin-top:11px}nav li.level-3{font-size:14px;margin-left:24px}table{width:100%;border-collapse:collapse;margin:20px 0;font-size:13px;line-height:1.65;table-layout:fixed}th{background:#e8f1f4;text-align:left;font-weight:650}th,td{border:1px solid #d8e2e8;padding:10px 11px;vertical-align:top;overflow-wrap:anywhere;word-break:normal}tbody tr:nth-child(even){background:#f8fafb}.table-wrap{width:100%;overflow-x:auto}.callout{border-left:4px solid #c48a28;padding:18px 22px;background:#fff7e8;margin:24px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f5f8;border:1px solid #dbe5eb;border-radius:6px;padding:15px;font:12px/1.7 ui-monospace,Menlo,monospace}code{font-family:ui-monospace,Menlo,monospace;font-size:.88em;overflow-wrap:anywhere}li{margin:9px 0}figure{margin:28px 0;padding:20px;border:1px solid #dbe5eb}svg{width:100%;height:auto}figcaption{font-size:12px;color:#526577}.toolbar{position:sticky;top:0;display:flex;justify-content:flex-end;gap:12px;background:#eef2f5ed;padding:10px 22px;z-index:2}.toolbar a,.toolbar button{border:1px solid #c8d5df;background:white;color:#174a68;padding:7px 13px;border-radius:5px;font:13px sans-serif;cursor:pointer}footer{font-size:12px;color:#607080;border-top:1px solid #dbe5eb;margin-top:40px;padding-top:18px}@media(max-width:700px){main{margin:0;padding:24px 20px}h1{font-size:29px}.cards{grid-template-columns:1fr}table{font-size:11px}th,td{padding:7px}}@page{size:A4;margin:17mm 14mm 18mm}@media print{html{scroll-behavior:auto}body{background:#fff;font-size:10.5pt;line-height:1.7;color:#192733}main{margin:0;max-width:none;padding:0;box-shadow:none}.toolbar{display:none}h1{font-size:28pt}h2{font-size:17pt;margin-top:23pt;break-after:avoid}h3{font-size:12.5pt;break-after:avoid;margin-top:17pt}p{orphans:3;widows:3}header{break-after:avoid}.cards{break-inside:avoid}.cards b{font-size:18pt}nav{font-size:9pt;line-height:1.5;padding:10pt 15pt}nav li.level-3{font-size:8.8pt;margin-top:3pt}section{margin-top:14pt}table{font-size:8pt;line-height:1.48}th,td{padding:5pt 6pt}thead{display:table-header-group}tr{break-inside:avoid}.table-wrap{overflow:visible}pre{font-size:7.6pt;line-height:1.5}.callout,figure{break-inside:avoid}a{color:#185a7d}figure{padding:10pt}.eyebrow{font-size:9pt}footer{font-size:8pt}}'''
    document='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>验证码微调全过程与新手操作报告</title><style>'+css+'</style></head><body><div class="toolbar"><a href="#contents">目录</a><a href="微调全过程与新手操作报告.txt" download>纯文字版</a><button onclick="window.print()">打印 / 存为PDF</button></div><main>'+introduction+live+chart+body+'<footer>本报告只读取与保存已有实验材料；报告中的未来步骤没有自动执行。新数据采集持续状态请查看原进度文件。实验结论、版本和未完成项均以本报告时间点为界。</footer></main></body></html>'
    # Preserve evidence targets when the report is copied to SSD or printed
    # through the temporary local preview server. Never retain that server URL.
    def absolute_local_link(match):
        value=html.unescape(match.group(1));parsed=urlsplit(value)
        if parsed.scheme or value.startswith('#'): return match.group(0)
        target=(HERE/unquote(parsed.path)).resolve().as_uri()
        if parsed.fragment:target+='#'+parsed.fragment
        return 'href="'+html.escape(target,quote=True)+'"'
    document=re.sub(r'href="([^"]+)"',absolute_local_link,document)
    dest=HERE/'微调全过程与新手操作报告.html';dest.write_text(document)
    content=plain(introduction+live+body)
    content=re.sub(r'\n[ \t]*\n[ \t]*\n+','\n\n',content)
    (HERE/'微调全过程与新手操作报告.txt').write_text('验证码微调全过程与新手操作报告\n离线纯文字版；完整表格、跳转和证据链接请阅读HTML/PDF。\n\n'+content)
    inventory=dict(built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),han_characters=len(re.findall(r'[\u3400-\u9fff]',plain(document))),headings=len(headings),run_locators=len(snapshot['runs']),asset_locators=len(snapshot['assets']),source_parts=[dict(file='parts/'+f,sha256=hashlib.sha256((HERE/'parts'/f).read_bytes()).hexdigest()) for f in ['overview.html','manual.html','experiments.html','appendix.html']],html_bytes=dest.stat().st_size,external_network_required=False,training_automatic=False)
    (HERE/'build-metadata.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2))
    print(json.dumps(inventory,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
