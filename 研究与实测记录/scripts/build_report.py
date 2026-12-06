from pathlib import Path
import json,html,base64,statistics,datetime
Q=Path(__file__).resolve().parents[1];B=Q.parent/'ocr-benchmark-20261130-203230';public=json.loads((Q/'public-results.json').read_text());old=json.loads((B/'summary.json').read_text());manifest=json.loads((Q/'manifest.json').read_text());follow=json.loads((Q/'followup-results.json').read_text());verify=json.loads((Q/'verification.json').read_text()) if (Q/'verification.json').exists() else {}
S={
 'tess':'https://github.com/tesseract-ocr/tesseract',
 'quality':'https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html',
 'faq':'https://tesseract-ocr.github.io/tessdoc/FAQ.html',
 'tessdata':'https://tesseract-ocr.github.io/tessdoc/Data-Files.html',
 'ppv5':'https://www.paddleocr.ai/v3.3.0/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5.html',
 'pprec':'https://www.paddleocr.ai/v3.3.0/en/version3.x/module_usage/text_recognition.html',
 'dddd':'https://github.com/sml2h3/ddddocr',
 'trainer':'https://github.com/sml2h3/dddd_trainer',
 'muggle':'https://pypi.org/project/muggle-ocr/',
 'mugglebackup':'https://github.com/simonliu009/muggle-ocr',
 'glm':'https://github.com/zai-org/GLM-OCR',
 'glmcard':'https://huggingface.co/zai-org/GLM-OCR',
 'glmpaper':'https://arxiv.org/html/2603.10910v2',
 'vl':'https://www.paddleocr.ai/v3.3.0/en/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL.html',
 'vlpaper':'https://arxiv.org/html/2510.14528v4',
 'newvl':'https://www.paddleocr.ai/main/en/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.6.html',
 'omni':'https://github.com/opendatalab/OmniDocBench',
 'ticket':'https://github.com/nakaka/ticket-captcha'
};titles={'tess':'Tesseract 官方仓库','quality':'Tesseract 图像质量指南','faq':'Tesseract 官方FAQ','tessdata':'Tesseract 官方模型说明','ppv5':'PP-OCRv5 官方介绍与分场景指标','pprec':'PP-OCR 识别模块与模型大小','dddd':'ddddocr 官方仓库与使用说明','trainer':'dddd_trainer 官方训练工具','muggle':'Muggle 原PyPI地址，本次访问404','mugglebackup':'Muggle 1.0.3第三方备份说明','glm':'GLM-OCR 官方仓库','glmcard':'GLM-OCR 官方模型卡','glmpaper':'GLM-OCR 技术报告v2，2026-03-16','vl':'PaddleOCR-VL 初版官方介绍','vlpaper':'PaddleOCR-VL 技术报告v4，2025-11-25','newvl':'PaddleOCR-VL-1.6 新版官方介绍','omni':'OmniDocBench 官方评测与版本说明','ticket':'ticket-captcha 上游仓库'}
(Q/'sources/references.json').write_text(json.dumps([{'id':k,'title':titles[k],'url':v,'accessed':'2026-11-30','type':'第三方备份，仅说明备份情况' if k=='mugglebackup' else '失效原始地址，不据此推断技术能力' if k=='muggle' else '作者论文或官方文档'} for k,v in S.items()],ensure_ascii=False,indent=2))
H=html.escape
ref=lambda k:f'<a class="ref" href="{S[k]}">{H(titles[k])}</a>'
body=[]
def a(x):body.append(x)
def p(lead,text):a('<p><strong>'+lead+'</strong>'+text+'</p>')
def section(n,title):a(f'<section id="s{n}"><h2>{n}　{title}</h2>')
def end():a('</section>')
def table(head,rows):a('<div class="wide"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>')
def percent(x):return '—' if x is None else f'{x:.2%}'
def ms(x):return '—' if x is None else f'{x*1000:.1f}'
names={'tesseract_public':'Tesseract 4.1.1','ppocr_public':'PP-OCRv5 mobile','ddddocr_default':'ddddocr 默认','ddddocr_beta':'ddddocr beta','muggle_ocr_cpu':'Muggle OCR','muggle_captcha_cpu':'Muggle Captcha','fpyzm_legacy':'历史 fpyzm','glm_public':'GLM-OCR','paddlevl_public':'PaddleOCR-VL 初版0.9B'}
a('''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OCR特点与实际效果对比报告</title><style>body{font:16px/1.85 system-ui,"Noto Sans CJK SC",sans-serif;color:#172d42;background:#f1f4f8;margin:0}main{max-width:1400px;margin:auto;padding:38px 26px}header,section{background:#fff;border:1px solid #dae3ec;border-radius:12px;margin:22px 0;padding:28px 34px}header{border-top:7px solid #174d7a}h1{font-size:31px;line-height:1.45;margin-bottom:8px}h2{font-size:23px;color:#174d7a;border-bottom:1px solid #dce5ed;padding-bottom:9px}h3{font-size:19px;color:#174d7a;margin-top:28px}p{margin:14px 0}strong{font-weight:650}table{width:100%;border-collapse:collapse;font-size:13px;line-height:1.65;margin:16px 0}td,th{border:1px solid #d9e2eb;padding:10px 12px;text-align:left;vertical-align:top}th{background:#eaf0f6}.wide{overflow-x:auto}a{color:#086eab;text-decoration:none}a:hover{text-decoration:underline}.ref{font-size:13px;margin-left:6px}.small{font-size:13px;color:#5c6b7a}.callout{background:#fff3d8;border-left:4px solid #d18e13;padding:15px 20px}.good{background:#e9f5f0;padding:15px 20px}nav{line-height:2.2}code,pre{font-family:ui-monospace,monospace;font-size:13px;overflow-wrap:anywhere;white-space:pre-wrap}pre{background:#f3f6fa;padding:14px}details{margin:15px 0;border:1px solid #dce5ed;padding:12px}summary{cursor:pointer;font-weight:650}img{max-width:100%;background:white}.sample{max-height:350px;object-fit:contain;object-position:left}.warn{color:#9c3b18}@media print{body{background:#fff}main{padding:0}section,header{border:0;border-radius:0;padding:0;margin:15px 0}details{break-inside:avoid}a{color:inherit}.wide{overflow:visible}table{font-size:10px}nav{display:none}h2,h3{break-after:avoid}}</style></head><body><main><header><h1>OCR特点与实际效果对比报告</h1><p>公开资料核查与本机实测结合 · 2026年11月30日</p><p class="small">覆盖 Tesseract、PP-OCRv5、ddddocr、Muggle、GLM-OCR、PaddleOCR-VL，以及本地 fpyzm 与 ticket-captcha。新增16个官方公开标注区域，完成9种配置144次识别，并保留3次固定放大对照；同时引用此前57张验证码及清晰对照的测试结果。</p><nav>'''+ ' · '.join(f'<a href="#s{i}">{t}</a>' for i,t in [(1,'主要结论'),(2,'比较口径'),(3,'各OCR特点'),(4,'公开评测'),(5,'新增实际测试'),(6,'验证码结果'),(7,'场景选型'),(8,'资源与部署'),(9,'复核与后续'),(10,'证据与来源')])+ '</nav></header>')
section(1,'主要结论')
p('本机实际表现支持“按场景选择”，不支持只看一个总分决定所有任务。','本轮普通印刷区域中，PP-OCRv5 mobile 的字符错误率为3.86%；中文手写区域中，PaddleOCR-VL 为8.66%、PP-OCR为11.63%、GLM-OCR为22.03%。这些都来自每组4个已定位区域，说明当前样本中的表现，不能外推为任意文档的准确率。')
p('表格和公式确实体现了视觉语言OCR的能力，但输出结构仍需要检查。','4个表格中，GLM-OCR和PaddleOCR-VL均返回了HTML表格；原始字面TEDS均值分别为91.95%和91.15%，仅看结构时分别为98.21%和92.29%。普通PP-OCR能读出部分或全部单元格文字，但本轮使用的普通OCR接口不生成表格结构；不能拿它代替PP-Structure或表格专用模块来比较。')
p('公开高分并不能保证低清输入稳定。','123×142像素的报纸片段使GLM-OCR出现重复生成并触及1024-token上限；该图的字符错误率达到778.87%，因为大量插入也计入编辑距离。固定放大3倍后，其错误率降到3.52%，PaddleOCR-VL也由76.76%降到2.82%；相同处理却使PP-OCR从8.45%升到16.90%。原始成绩和放大结果均保留，未挑选较好的结果覆盖原测试。')
p('验证码适合另设评价体系，不能从文档榜单推断。','此前31张历史带标签验证码中，Muggle Captcha命中10张，主要是英文数字；普通PP-OCR、Tesseract均未整串命中。反过来，验证码模型读取多行文档的效果也很差。对于当前含中文、颜色筛选、扭曲和干扰的验证码，现有结果尚不足以确认可用方案。')
a('<div class="callout"><strong>是否与网上评测一样？</strong>能力方向大体一致：普通文字、复杂结构、窄域验证码各有适用模型；具体数字和排名没有被本轮复现。公开榜单测完整文档及多种结构，本轮测固定的小规模区域，并额外限制图像与输出以控制资源。结果能验证优缺点和暴露失败条件，不能称为完整OmniDocBench复现。</div>');end()
section(2,'比较口径与版本边界')
p('“OCR效果”至少包含读字、恢复结构和完成业务三个层次。','读出字符，不等于知道表格的行列、合并关系或公式的上下标；输出结构正确，也不等于发票号码、金额、指定颜色验证码等业务答案正确。因此本报告分别讨论文本CER、表格TEDS/结构TEDS、公式LaTeX诊断和验证码整串命中，不将它们压成一个综合排行榜。')
p('本机配置与网上其他版本必须区分。','普通OCR服务实际使用PP-OCRv5_mobile_det和PP-OCRv5_mobile_rec；Tesseract为4.1.1；ddddocr为1.6.1；Muggle为1.0.3。PaddleOCR-VL使用已有初版0.9B服务，并非VL-1.5或VL-1.6；公开材料已存在新版，不能把新版成绩记在本机模型名下。'+ref('newvl'))
p('公开指标的定义影响解读。','CER为插入、删除、替换的总编辑距离除以真值字符数，越低越好，可超过100%，并不是“1减CER就得到业务正确率”。表格TEDS越高越好；TEDS-S只比较结构。OmniDocBench v1.5的Overall结合文本编辑距离、表格TEDS和公式CDM，94.62这样的总分不等于94.62%的发票或验证码一次全对。'+ref('omni'))
p('本轮没有将未测试场景写成已验证效果。','本机新增测试覆盖印刷文字、中文手写、表格和印刷公式；英文手写、印章、自然场景照片、图表数据提取和完整票据字段提取主要依据公开资料讨论。没有给这些未实测场景编造本机准确率，也没有启动全量公开榜单或高并发测试。');end()
section(3,'各OCR的特点、优势与局限')
a('<h3>Tesseract：适合规范印刷文本和传统文档转换</h3>')
p('它是文字识别引擎，擅长已有稳定版面的印刷文档流程。','Tesseract 4加入LSTM行识别，支持百余种语言，并可生成文本、TSV、hOCR及可搜索PDF。适合需要离线运行、坐标或文本层输出的传统工具链，不能把它当成原生表格、公式结构生成器。'+ref('tess'))
p('优点是接口成熟、CPU使用方便，模型选择也清楚。','官方区分fast与best模型，前者偏速度，后者偏识别质量且可作为部分微调流程的基础。清晰扫描件可作为候选，但模型、语种和分割模式都影响效果；本机此前4张清晰原图对照均命中。'+ref('tessdata'))
p('缺点集中在低清、噪声、倾斜和手写。','官方明确指出手写并非其强项，也建议检查缩放、二值化和版面分割。本轮使用chi_sim+eng、段落模式PSM 6：印刷CER38.84%、手写CER97.28%；这些是当前配置的结果，不能据此断言所有Tesseract版本和参数都一样。'+ref('faq')+ref('quality'))
a('<h3>PP-OCRv5：适合常规中英文文字和可拆分的OCR流水线</h3>')
p('它通常先检测文字区域，再逐行识别，输出文字及位置、置信度等信息。','v5加强了手写、繁体、日文、竖排和部分生僻字等场景。mobile与server是不同配置，前者偏轻量，后者偏质量；本机测试的是mobile，未测试server配置，也未以普通OCR接口替代整个PP-Structure文档解析系统。'+ref('ppv5')+ref('pprec'))
p('优点是可以在CPU上完成较实用的中英文文字提取。','本轮印刷CER3.86%，4张清晰原图对照全部命中；对中文手写也取得11.63%的CER。它适合作为普通图片或票据文字识别的基础，但从文字到发票字段仍要补充区域匹配、字段规则和校验。')
p('缺点是检测、识别和业务处理会分别产生误差。','短小、扭曲、彩色干扰验证码与常规文本分布不同；本轮历史验证码整串0/31。对表格而言，普通OCR识别出单元格中的字，并不自动恢复跨行跨列关系；对公式也可能把上下标和平面文字串在一起。')
a('<h3>ddddocr：偏向短字符验证码的轻量本地识别</h3>')
p('它提供离线验证码识别，而不是完整文档理解系统。','官方提供默认模型common_old.onnx、beta模型common.onnx，以及颜色过滤、字符范围限制和自定义ONNX等能力。模型选择需要以实际验证码验证，beta并不代表所有输入都更好。'+ref('dddd'))
p('优点是部署简单、CPU调用很快，适合做验证码基线。','本机默认模型文件13.61MB，beta为54.09MB；历史验证码单次调用中位数约3.4ms和6.5ms，整串分别命中4/31和5/31。beta多命中一张，但其字符错误率反而更高，说明“整串命中”和“逐字表现”不能混为一谈。')
p('局限是泛化效果取决于验证码样式，SDK功能也不等于业务完成。','有颜色过滤入口，不等于模型理解“只输入蓝字”的完整任务；需要确保过滤后的笔画完整、字符顺序正确。需要定制时，上游另有训练工具。本轮没有用颜色过滤优化成绩，也没有用它对整页文档能力作排名。'+ref('trainer'))
a('<h3>Muggle OCR与Captcha：同一SDK中的两类窄域模型</h3>')
p('两个模式不能互相替代。','本机原始配置显示：OCR模式使用DOCUMENT_OCR字符集合和32像素高的输入处理；Captcha模式使用ALPHANUMERIC_LOWER字符集合。后者的字符集合不含中文，因此中文验证码并不是当前Captcha权重可输出的目标。以上来自本机yaml和SDK，不借用第三方文章推断。')
p('优点是已有模型小、推理快，特定样式下可能很有效。','本机ocr.pb为4.77MB、captcha.pb为2.63MB。Captcha在12张英文数字验证码中命中10张，但在4张清晰对照上没有整串命中；OCR模式则命中3/4清晰对照，却未命中历史验证码。模型大小相近，不代表适用范围相同。')
p('缺点是多行、结构化文档和维护便利性都需要额外考虑。','直接把多行区域交给这两个旧模型，本轮均出现大量漏字。网络核查中原PyPI地址返回404；第三方仓库自述为1.0.3备份，不能视为持续维护承诺。已有环境可作为基线保留，新部署宜固定包、权重和依赖来源。'+ref('muggle')+ref('mugglebackup'))
a('<h3>GLM-OCR：偏向文字、表格、公式及文档内容提取</h3>')
p('它是约0.9B参数的专用视觉语言OCR模型。','官方采用CogViT视觉编码器与GLM语言解码器；完整文档流程还包括版面分析与区域识别。其优势在于同一模型可以按任务生成文本、HTML表格或LaTeX公式，而不仅是返回平面字符串。'+ref('glm'))
p('优点是结构化表达能力较强，本轮表格与公式也有实际证据。','4个表格的结构TEDS均值98.21%；示例P12返回了与真值一致的表格结构和内容。公式P13中保留了V上方表示导数的点，说明模型能处理部分数学排版。普通OCR在这些位置可能只输出近似字符。')
p('缺点是低清输入可能触发错读或重复，输出格式也并非严格保证。','本轮P02的异常重复是真实失败，不应因公开总分较高而忽略。作者报告也列出了极低分辨率、严重扭曲、复杂表格与结构输出波动等限制；本轮固定放大后的改善说明预处理值得验证，但没有证明所有低清样本都能恢复。'+ref('glmpaper'))
p('任务提示要按官方支持方式使用。','模型卡区分Text Recognition、Table Recognition、Formula Recognition等提示，并对信息提取给出JSON schema要求。本轮按类别使用对应任务提示；没有把它当成任意指令都可靠的通用视觉聊天模型。'+ref('glmcard'))
a('<h3>PaddleOCR-VL：面向多语言文档与复杂元素解析</h3>')
p('它与普通PP-OCR属于不同技术路线。','初版VL核心为约0.9B参数模型，结合动态分辨率视觉编码与ERNIE语言模型，官方覆盖109种语言和文字、表格、公式、图表等元素。多语言覆盖不等于每种语言效果相同，更不等于专门训练过当前验证码。'+ref('vl'))
p('优点是在文字与复杂结构之间提供统一识别能力。','本轮中文手写CER8.66%，在4个手写区域中最低；4个表格均输出HTML，P12完整匹配。P11的单元格内容与官方标注非常接近，不过多出了一个空单元格，仍会影响结构指标。')
p('缺点是资源和部署链路较复杂，局部细节仍可能改变含义。','本机经现有API与VLM服务调用，耗时明显高于短字符CPU模型；这种链路差异不能直接解释为模型本体速度差异。P13中漏掉导数点，P09中合并单元格关系偏离标注；所以“能输出LaTeX或HTML”不能当作语义正确的验收标准。')
p('公开强项主要在文档任务，不能从中推断验证码效果。','原始技术报告在文档与元素级任务上报告了较强结果；本机此前31张干扰验证码仅整串命中2张，且忽略了大小写差异。复杂文档基准与人为干扰的短字符任务之间，存在明显的输入和目标差异。'+ref('vlpaper'))
a('<h3>历史fpyzm与ticket-captcha：要区分已有权重和可训练项目</h3>')
p('fpyzm是本机已有的旧专用模型，不是ticket-captcha的已训练版本。','本轮加载已有Keras权重、按原网络兼容推理；输出包括字符与颜色序列。其权重文件为2.28MB，历史验证码命中4/31，其中有1张混合字符；新输入仍存在漏字和误字。旧数据与权重是否严格独立没有得到证明，因此不能作为无偏泛化成绩。')
p('ticket-captcha更接近围绕特定验证码的数据与训练工程。','上游包含采集、标注、数据管理等流程，并有约90%的识别率自述；缺少与当前冻结测试一致的评测定义和可核验权重，不能据此承诺本机达到90%。此前检查的旧Paddle训练网络约6.94M参数，体量较小，但当前目录没有可用于本轮推理的已训练导出权重。'+ref('ticket'))
p('是否值得微调，首先取决于标签和验收集。','对于中文、颜色要求和当前网站样式，专用小模型有定制空间；但本轮没有训练，也没有证明调一次就会优于通用OCR。应先冻结当前样式的人工标签、定义最终按色答案，再比较从已有模型微调与专用模型训练的成本。');end()
section(4,'公开评测提供了什么证据')
p('PP-OCRv5公开数据说明其不同场景的难度差异。','以下数值来自同一份官方v5介绍中的文本识别表，转成百分数展示，属于作者给定评测集；不是本机结果，也不与本轮CER直接相减。'+ref('ppv5'))
table(['官方识别场景','v5 mobile_rec','v5 server_rec'],[['印刷中文','86.05%','90.13%'],['印刷英文','87.53%','86.79%'],['手写中文','41.66%','58.07%'],['手写英文','49.44%','58.06%']])
p('视觉语言OCR公开成绩主要体现文档的多元素能力。','以下选用原版PaddleOCR-VL和GLM-OCR技术报告中的OmniDocBench v1.5结果；总体指标和文本/公式/表格分项的定义不同。本报告没有将“当时领先”改写成“截至今天始终第一”。'+ref('glmpaper')+ref('vlpaper'))
table(['模型与版本','Overall↑','Text Edit↓','Formula CDM↑','Table TEDS↑','TEDS-S↑'],[['PaddleOCR-VL 初版0.9B','92.86','0.035','91.22','90.89','94.76'],['GLM-OCR 0.9B','94.62','0.040','93.90','93.96','96.39']])
p('没有统一数字时，应当保留不确定性。','本次查阅的Tesseract、ddddocr和Muggle资料没有提供可与上述两个文档模型直接横比的同口径成绩。第三方文章中的“99%”“全场景通用”等说法，没有被纳入本报告的量化结论。OmniDocBench数据和协议本身也在更新，复现时必须同时固定模型、数据版本、前处理和评测代码。'+ref('omni'));end()
section(5,'新增公开样本的实际测试结果')
p('测试输入来自官方示例库，并在推理前冻结。',f'固定OmniDocBench GitHub提交 <code>{json.loads((Q/"sources/repository.json").read_text())["commit"]}</code>，下载9张原始页面图片约3.70MB，从官方标注框裁剪16个区域：印刷4、中文手写4、表格4、公式4。按预先固定的哈希规则选择，保留6像素边缘；只有超过1280像素最长边或60万像素面积时才缩小。没有按模型成绩更换正式样本。')
p('测试按各模型能接受的入口执行。','文字区域：Tesseract使用PSM 6，PP-OCR使用普通检测识别服务；验证码模型作为适用范围之外的对照。表格/公式：GLM-OCR和PaddleOCR-VL使用各自支持的任务提示，其余模型只按普通OCR读取。所有模型串行调用，未微调。')
p('文本分数按官方原始标签计算，但没有重做整套OmniDoc匹配。','对本轮文本只做Unicode NFKC和空白去除，保留大小写及标点差异；CER按组累计编辑距离/累计标签字符数。两页笔记的标注本身含少量排版、拼写或空白疑点，P01也有邮箱I/l形近差异；这些均作为复核点保留，没有为模型改答案。')
rows=[]
for e in ['ppocr_public','tesseract_public','glm_public','paddlevl_public','muggle_ocr_cpu','ddddocr_default','ddddocr_beta','muggle_captcha_cpu','fpyzm_legacy']:
 g=public['engines'][e]['groups'];role='普通文字' if e in ['ppocr_public','tesseract_public'] else '文档VLM' if e in ['glm_public','paddlevl_public'] else '短字符/旧模型，跨场景对照';rows.append([names[e],role,percent(g['printed']['cer']),f'{g["printed"]["exact"]}/4',percent(g['handwritten']['cer']),f'{g["handwritten"]["exact"]}/4',ms(g['printed']['median_seconds'])])
table(['配置','任务定位','印刷CER↓','印刷整块全对','手写CER↓','手写整块全对','印刷耗时中位/ms'],rows)
a('<p class="small">每组仅4块；GLM印刷组305.23%的CER包含P02异常重复，未删除该失败。短字符模型被直接输入多行区域，结果用于说明边界，不用于给各类OCR作跨任务总排名。</p>')
a('<h3>低分辨率报纸片段的固定放大对照</h3>')
p('对照针对已暴露的单个失败，属于探索实验。','正式P02保持123×142像素，追加对照固定为3倍Lanczos放大，变成369×426；同一张图交给PP-OCR、GLM-OCR和PaddleOCR-VL各识别一次。它可以观察尺度敏感性，不能作为独立验收集，也未替换正式组内分数。')
fr=[]
for x in follow['results']:
 base=x['engine'].removesuffix('_up3');before=next(r for r in public['records'] if r['engine']==base and r['sample_id']=='P02');fr.append([names[base],percent(before['metrics']['text_cer']),percent(x['cer']),before.get('finish_reason') or '服务未提供',x['finish_reason'] or '服务未提供'])
table(['模型','原图CER↓','3倍图CER↓','原图结束原因','3倍图结束原因'],fr)
p('改善说明工程条件重要，但不能认为放大普遍有效。','GLM原图触及长度上限，放大后正常结束；Paddle也明显改善；PP-OCR则退化。自动化流程应在独立样本上验证缩放规则，并对异常长输出、重复内容和数字字段设置检查。')
a('<h3>表格：把字符、结构和等价表示分开看</h3>')
p('结构评分复用了官方TEDS实现。','计算前统一th/td、去除thead/tbody/tfoot包装和空白；基础TEDS仍按字面内容比较。另列“常见数学符号统一”TEDS，仅将单元格中配对美元符内的\\pm、\\times、\\cdot、\\%等转为可见符号。这是本轮附加诊断，不是复刻公开榜单的整套预处理。')
table(['模型','4表原始字面TEDS↑','常见数学符号统一后TEDS↑','仅结构TEDS↑','单张中位/ms'],[[names[e],percent(public['engines'][e]['groups']['table'][k]) if k!='median_seconds' else ms(public['engines'][e]['groups']['table'][k]) ] for e in [] for k in []] if False else [[names[e],percent(public['engines'][e]['groups']['table']['teds']),percent(public['engines'][e]['groups']['table']['teds_symbols']),percent(public['engines'][e]['groups']['table']['teds_structure']),ms(public['engines'][e]['groups']['table']['median_seconds'])] for e in ['glm_public','paddlevl_public']])
p('P11揭示了格式差异如何影响数字。','GLM把“$ \\pm $”输出为可见的±，若按字面比较会受罚；统一该表示后，其4表TEDS由91.95%变为97.69%。这不是重新识别带来的提升，也不能说模型准确率提高5.74个百分点。Paddle保留了类似原标签的LaTeX写法，但某些空单元格与合并关系仍有差异。')
p('P09与P12说明复杂结构仍会出错。','简单P12两个VLM均得TEDS 100%；复杂P09中，GLM结构TEDS92.86%，Paddle71.43%。后者即便表中文字顺序正确，合并关系也会使结构得分下降。普通OCR没有HTML表格输出，本报告将其结构分数记为不适用，而不是记0分。')
a('<h3>公式：能输出LaTeX，不代表每个符号都对</h3>')
p('本轮公式分数只是LaTeX字符串诊断。','去掉外层公式定界符、空白、\\left/\\right及部分排版空格后计算编辑距离，没有执行渲染与CDM，所以不能与公开公式CDM直接比较。\\bf与\\mathbf、aligned环境、英文排版等差异，即使渲染近似，也可能产生字符串错误。')
table(['模型','4公式LaTeX编辑错误率↓','字面完全一致','调用中位/ms'],[[names[e],percent(public['engines'][e]['groups']['formula']['latex_cer']),f'{public["engines"][e]["groups"]["formula"]["latex_exact"]}/4',ms(public['engines'][e]['groups']['formula']['median_seconds'])] for e in ['glm_public','paddlevl_public']])
p('P13包含一个真实语义差异。','原图和标签中的V带有导数点，GLM输出保留了点，Paddle该次输出漏点；这会改变数学含义。与此同时，GLM仍因粗体命令和标点写法不同而无法达到字面完全一致。因此既不能用“0/4字符串完全一致”断言公式全错，也不能把流畅LaTeX当作全部正确。');end()
section(6,'验证码测试与文档测试为什么不同')
p('历史带标签验证码反映的是短串全对能力。','此前固定31张历史样本，包含英文数字12、混合12、中文7；另有4张清晰对照和22张当前未标注图片。下表保留此前口径：去空白并忽略英文字母大小写，必须整串一致才算命中。')
rows=[]
for e,v in old['engines'].items():
 g=v['groups']['legacy_labelled'];ss=v['strata'];rows.append([v['title'],f'{g["case_insensitive_correct"]}/31',percent(g['case_insensitive_correct']/31),f'{ss["latin"]["correct_ci"]}/12',f'{ss["mixed"]["correct_ci"]}/12',f'{ss["chinese"]["correct_ci"]}/7',ms(g['median_seconds'])])
table(['配置','整串命中','比例','英文数字','混合','中文','中位/ms'],rows)
p('Muggle Captcha的领先只适用于这组英文数字样式。','10/12不代表中文任务有83.3%成功率；当前Captcha字符集合本来就不含中文。ddddocr默认与beta也主要在英数样本得分。历史模型fpyzm有一次混合串命中，但样本很少，且训练集独立性没有证明。')
p('颜色和当前样式仍是独立的验收问题。','此前测试全部字符识别，没有计最终指定颜色答案的成功率。当前22张新样本没有人工真值，不提供准确率；肉眼印象、模型互相同意或旧项目约90%的自述，都不能替代当前盲标验收。')
a(f'<p><a href="../{B.name}/OCR测试报告.html">此前完整验证码实测报告</a> · <a href="../{B.name}/results.csv">此前逐条结果CSV</a></p>');end()
section(7,'按实际业务选择的建议')
p('选择依据应是输入类型、输出要求和当前验证结果。','以下是结合官方能力与本轮结果作出的场景判断，未测试的场景不附本机准确率。建议用于安排下一步验证，不能把候选方案当成已经交付的识别质量承诺。')
table(['业务场景','优先验证的路线','本轮支持与限制'],[['普通中英文截图、扫描文字','PP-OCR；版面规范时也可比较Tesseract','PP-OCR本轮印刷CER较低；Tesseract需验证语种和分割配置'],['可搜索PDF、传统文本层工具链','Tesseract或OCR+PDF工具','Tesseract官方有文本层输出；本轮没有整册PDF测试'],['中文手写笔记','PaddleOCR-VL、PP-OCR，再比较GLM-OCR','4个手写区域支持该验证顺序；英文手写未实测'],['表格导出、跨行跨列表头','GLM-OCR、PaddleOCR-VL或专用表格流水线','两VLM实际输出HTML，但复杂合并单元格仍有差异'],['教材与论文公式','公式任务模型或两个VLM的公式模式','本轮能表达LaTeX，存在漏导数点；要验证渲染和符号'],['固定英文数字验证码','Muggle Captcha、ddddocr及定制小模型','对特定样式有效；必须单独冻结当前样式验收集'],['中文、多色、带强干扰验证码','含中文字符集合的专用训练/微调路线','目前无足够当前真值证明通用模型可直接达到业务要求'],['发票、身份证等字段提取','OCR/文档VLM+字段匹配与校验','本轮未测试完整字段集；读字不等于字段值正确'],['印章、图表、自然照片小字','按公开模型能力选候选，再专项实测','不能用本文表格或验证码成绩代替这些场景的结果']])
p('当前系统可采用“通用OCR基础能力＋专门业务处理”的思路。','普通文档先使用成本可控的文字识别；需要表格、公式或复杂布局时调用对应解析流程；验证码建立独立数据与评测。对于金额、编号、日期和颜色筛选，应保留规则校验和人工复核入口，避免将识别结果直接当成已校验事实。');end()
section(8,'模型大小、运行成本与本次资源控制')
p('文件大小、参数量、进程内存和显存不是一回事。','小模型文件可能依赖较大的TensorFlow或ONNX运行时；VLM服务的CPU客户端只有几十MB，也不代表模型占用几十MB。两种0.9B模型按每参数2字节估算，理论参数载荷约1.8GB，实际还要加视觉处理、激活、缓存、框架与服务开销。该估算不是本机测得的最低显存。')
table(['模型','大小依据','部署含义'],[['Tesseract','按所选语言traineddata变化，不是单一固定模型大小','CPU可运行；fast/best、语种和分割参数影响效果'],['PP-OCRv5 mobile/server_rec','官方识别模块存储约16MB/81MB，非全流水线大小','还需检测、前处理和运行时；本机服务CPU运行'],['ddddocr默认/beta','本机ONNX文件13.61MB/54.09MB','本轮CPU；短串调用很快，场景变化仍需测试'],['Muggle OCR/Captcha','本机GraphDef文件4.77MB/2.63MB','文件小，但框架进程观测内存明显大于文件'],['fpyzm历史权重','本机Keras权重2.28MB','只代表该旧模型权重，不代表ticket-captcha'],['GLM-OCR/PaddleOCR-VL','官方均约0.9B参数','适合结构任务；输入分辨率、输出长度和服务配置影响资源'],['ticket-captcha旧训练网络','此前本机检查约6.94M参数；不含已训练权重成绩','训练工程与可用模型应分别验收']])
a('<p class="small">PP-OCR文件大小来源：'+ref('pprec')+'；Tesseract模型差异：'+ref('tessdata')+'。其余本机文件尺寸记录在本次local-model-facts.json。</p>')
p('本轮继续遵守不动原数据、不改变已有服务状态。','仅在新报告目录保存公开数据副本、裁剪图、脚本和结果。复用测试前已运行的本机OCR服务，未新增GPU模型、未启动或停止Docker服务；CPU模型每次独立启动，结束后退出。TEDS所需的小型依赖仅安装到本次scripts/vendor目录，没有修改全局包环境。')
p('测试用量受控，但不能将短样本结果当作容量测试。','并发1、batch 1、图像最大60万像素；VLM输出上限1024 tokens，HTTP超时90秒。CPU自有进程树RSS保护阈值6GiB、系统可用内存底线16GiB；GPU请求前检查3号卡空闲不少于6144MiB。所有任务完成后核对容器启动时间、重启计数、健康状态和OOM日志。')
if verify:p('资源与状态核验结果。',f'本次新增公开测试及放大对照共147次调用，全部返回成功，另有GLM原图1次因长度上限截断；资源采样最低可用系统内存 {verify.get("min_available_ram_gib",0):.2f} GiB，未发现OOM相关日志，相关容器未发生重启，本次CPU测试进程已退出。API成功与文字正确仍是两回事。')
p('关于此前提到的Mac M4 32GB。','本报告的速度、资源与识别结果来自当前Linux主机，没有实测M4。参数量或权重文件能放入统一内存，只说明存储条件的一部分；推理后端、算子支持、训练优化器状态和激活还需另行确认，不能照搬本机GPU服务的显存或速度结果。');end()
section(9,'与公开评测的一致性及下一步验收')
p('一致的部分是能力边界。','PP-OCR在常规文字上实用，Tesseract的手写表现受限，文档VLM更适合表格和公式，验证码模型在短串窄域中才有优势。这些方向在公开资料与本轮实测中均有依据；但本轮样本和资源约束不足以确认公开榜单里的精确排名。')
p('不一致或不能直接对照的部分是分数与局部失败。','本机Paddle手写优于GLM，某些印刷图却是PP-OCR更稳；低清图还使GLM异常重复。它们不构成“公开评测造假”的证据，也不应被公开高分掩盖。输入分辨率、裁剪定位、提示词、结束长度、标签差异和评测归一化都需要一起分析。')
p('下一步应建立当前业务的固定验收集。','将当前验证码按红黄蓝黑、中文/英数/混合、字符数量和干扰程度分层，盲标全部字符及最终目标色答案。普通文档则增加独立的票据、手写、复杂表格与小字样本，冻结后再调整预处理；模型选择后用新样本复验，避免用同一批失败图反复调参形成乐观结论。')
p('如果需要复现榜单，应单列完整评测任务。','固定OmniDocBench数据与评测分支、模型权重版本，恢复完整页面的版面分析、匹配和任务后处理，并运行公式CDM。该任务的输入和资源量明显大于本轮区域诊断，应在空闲资源下分批执行，不能把这16个区域的TEDS或CER改名为完整Overall。');end()
section(10,'逐图记录与资料来源')
p('每个结论可以回到原图、原始响应和评分步骤复核。','下方显示16个公开区域及每个引擎的输出摘要；完整模型输出、HTTP响应、请求参数、耗时与错误记录保留在JSON。长输出仅在页面中截断展示，原始文件没有截断。原始标注冻结在manifest，评分脚本和初版评分结果也保留。')
for sample in manifest['samples']:
 sid=sample['id'];a(f'<details><summary>{sid}　{H(sample["kind"])}　输入{sample["input_size"]}　官方标注{sample["annotation_id"]}</summary>');url='data:image/png;base64,'+base64.b64encode((Q/sample['image']).read_bytes()).decode();a(f'<img class="sample" src="{url}" alt="{sid}公开样本"><p class="small">来源：<a href="{sample["source_url"]}">{H(sample["source_page"])}</a>；样本哈希：<code>{sample["sha256"]}</code></p>')
 rs=[]
 for e in names:
  r=next(x for x in public['records'] if x['engine']==e and x['sample_id']==sid);text=r['prediction'];preview=text[:260]+('……（页面省略，完整见JSON）' if len(text)>260 else '');metrics=r['metrics'];score='CER '+percent(metrics['text_cer']) if 'text_cer' in metrics else 'TEDS '+percent(metrics.get('teds')) if sample['task']=='table' else ('LaTeX诊断 '+percent(metrics['latex_cer']) if e in ['glm_public','paddlevl_public'] else '普通读字，未作数学语义评分');rs.append([names[e],'<code>'+H(preview)+'</code>',score,ms(r['seconds']),f'<a href="{r["response_file"]}">原始JSON</a>'])
 table(['引擎','输出摘要','本轮指标','耗时/ms','证据'],rs);a('</details>')
a('<h3>文件索引</h3>')
files=[('public-results.csv','新增公开样本逐条结果CSV'),('public-results.json','新增公开样本完整评分JSON'),('manifest.json','正式样本与官方标签清单'),('followup-results.json','放大对照结果'),('followup-manifest.json','放大对照冻结清单'),('verification.json','服务、进程、文件与OOM核验'),('services-before.json','相关服务测试前状态'),('services-after.json','相关服务测试后状态'),('resource-policy.json','资源控制配置'),('local-model-facts.json','本机模型与字符集合核查'),('scripts/evaluate.py','评分脚本'),('sources/table_metric.py','固定提交下的官方TEDS实现'),('sources/references.json','网络来源登记')]
a('<p>'+' · '.join(f'<a href="{f}">{label}</a>' for f,label in files)+'</p>')
a('<h3>主要网络来源</h3>')
table(['来源','用途及边界'],[[ref(k),{'muggle':'仅记录失效原始地址；本次404。','mugglebackup':'备份仓库自身说明；不作官方持续维护依据。','omni':'基准定义、协议版本和公开样本来源。','newvl':'证明存在新版本；其成绩未计入本机初版结果。'}.get(k,'作者论文或官方文档；公开指标均保留对应模型、场景和评测口径。')] for k in S])
a('<p class="small">本报告检索与实际验证日期：2026年11月30日。实际调用仅访问本机OCR服务，未将本地验证码上传到外部OCR服务。公开样本与官方示例来自上述固定GitHub提交；报告不是全量基准复现。</p>');end();a('</main></body></html>')
(Q/'OCR特点与实际效果对比报告.html').write_text(''.join(body),encoding='utf-8');print('Wrote report bytes',(Q/'OCR特点与实际效果对比报告.html').stat().st_size)
