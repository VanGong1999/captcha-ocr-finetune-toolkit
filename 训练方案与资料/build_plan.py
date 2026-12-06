from pathlib import Path
import json,html
Q=Path(__file__).resolve().parent;obs=json.loads((Q/'observations.json').read_text());out=[]
def a(s):out.append(s)
def p(lead,s):a('<p><strong>'+lead+'</strong>'+s+'</p>')
def h(n,t):a(f'<section id="s{n}"><h2>{n}　{t}</h2>')
def end():a('</section>')
def table(cols,rows):a('<div class="wide"><table><tr>'+''.join('<th>'+s+'</th>' for s in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(s)+'</td>' for s in row)+'</tr>' for row in rows)+'</table></div>')
def code(s):a('<pre><code>'+html.escape(s)+'</code></pre>')
R={
'mps':('PyTorch 2.15 MPS文档','https://docs.pytorch.org/docs/2.15/notes/mps.html'),
'release':('PyTorch 2.15版本要求','https://pytorch.org/blog/pytorch-2-15-release-blog/'),
'ctc':('PyTorch 2.14加入MPS CTC前向与反向','https://pytorch.org/blog/pytorch-2-14-release-blog/'),
'mem':('MPS进程分配额度的定义','https://docs.pytorch.org/docs/2.15/generated/torch.mps.set_per_process_memory_fraction.html'),
'flags':('MPS环境变量与回退','https://docs.pytorch.org/docs/2.15/mps_environment_variables.html'),
'pp':('PaddleOCR识别模型训练说明','https://www.paddleocr.ai/v3.3.0/en/version3.x/module_usage/text_recognition.html'),
'ppconfig':('PP-OCRv5 mobile识别训练配置','https://github.com/PaddlePaddle/PaddleOCR/blob/main/configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml'),
'ppmem':('Paddle分配器限额源码，实施时须固定版本复核','https://github.com/PaddlePaddle/Paddle/blob/develop/paddle/common/flags.cc'),
'dddd':('dddd_trainer官方平台说明','https://github.com/sml2h3/dddd_trainer'),
'cuda':('NVIDIA CUDA兼容性说明','https://docs.nvidia.com/deploy/cuda-compatibility/latest/'),
'air':('Apple M4 MacBook Air无风扇设计说明','https://www.apple.com/newsroom/2025/03/apple-introduces-the-new-macbook-air-with-the-m4-chip-and-a-sky-blue-color/'),
}
def ref(k):t,u=R[k];return f' <a class="ref" href="{u}">{t}</a>'
a('''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>验证码模型增强三套完整方案</title><style>body{font:16px/1.85 system-ui,"Noto Sans CJK SC",sans-serif;background:#f3f6fa;color:#19334b;margin:0}main{max-width:1280px;margin:auto;padding:32px 25px}header,section{background:white;border:1px solid #dbe4ee;border-radius:12px;margin:22px 0;padding:28px 32px}header{border-top:6px solid #185c8c}h1{font-size:30px;line-height:1.4}h2{font-size:23px;color:#15517c;border-bottom:1px solid #d9e3ed;padding-bottom:8px}h3{font-size:19px;color:#15517c;margin-top:26px}p{margin:14px 0}table{width:100%;border-collapse:collapse;font-size:13px;line-height:1.65;margin:18px 0}th,td{border:1px solid #d9e3ed;text-align:left;vertical-align:top;padding:11px}th{background:#eaf1f7}.wide{overflow-x:auto}pre{background:#f2f5f9;padding:18px;white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}code{font-family:ui-monospace,monospace}a{color:#096da6;text-decoration:none}.ref,.small{font-size:13px}.small{color:#647789}.note{border-left:4px solid #d7981d;background:#fff5df;padding:16px 20px}.flow{background:#eaf4f7;padding:17px 20px;line-height:2.2}.tag{background:#deedf6;padding:3px 8px;border-radius:5px}@media print{body{background:#fff}main{padding:0}section,header{border:0;border-radius:0;padding:0}h2,h3{break-after:avoid}table,pre{font-size:10px}a{color:inherit}.wide{overflow:visible}nav{display:none}}</style></head><body><main><header><h1>验证码模型增强三套完整方案</h1><p>M4 Mac本地训练 · 租用24GB RTX 4090 · 当前四卡SSH服务器</p><p class="small">2026年11月30日。本文是可执行工作的设计方案，环境命令与尚待实现的训练工程分开说明；未在Mac、租用实例或当前服务器启动训练，也未购买云资源。参数、阈值与验收目标为实施建议，最终耗时以小规模测速为准。</p><nav>'''+ ' · '.join(f'<a href="#s{i}">{t}</a>' for i,t in [(1,'选择结论'),(2,'资源现状'),(3,'模型路线'),(4,'数据标注'),(5,'Mac方案'),(6,'租卡方案'),(7,'当前服务器方案'),(8,'训练与验收'),(9,'工期费用'),(10,'部署回退'),(11,'交付与来源')])+ '</nav></header>')
h(1,'选择结论')
p('三种硬件都可以开展验证码模型增强，但最适合的实施方式不同。','M4 32GB适合数据整理、标注、CPU基线和轻量PyTorch模型训练；租用的24GB 4090足以对小型OCR识别模型做定向微调；当前四卡服务器的硬件也足够，真正约束是已有服务共享资源。无需为本任务上四卡分布式。')
p('建议先在Mac完成数据准备，再选择GPU训练地点。','若现有服务器能提供明确的空闲训练窗口，优先复用一张卡；若“现有服务完全不受训练竞争影响”是硬性要求，选择独立租卡。Mac独立训练是可行备选，但将旧Paddle工程迁移成MPS训练代码，需要额外开发与验证，未必比租卡更省总时间。')
table(['比较项','方案A：M4 Mac 32GB','方案B：租24GB 4090','方案C：当前SSH服务器'],[['能否做','能做轻量模型；MPS须验证','足够；建议单卡小OCR微调','足够；已有服务必须保留'],['首选模型路线','独立PyTorch轻量CTC；有匹配预训练权重才叫微调','官方PP-OCRv5 mobile识别预训练权重微调','复用B的微调配置，绑定单张GPU或CPU准备'],['首轮起步batch','4→8，稳定后再16','8→16→32，按实测增加','4→8→16，按服务影响和显存实测'],['主要约束','34GB磁盘余量、被动散热、MPS算子兼容','实例环境、计费、结果保存','同卡算力/带宽竞争、共享CPU与存储'],['新增租卡费','无，电力与本地时间另计','截图¥1.57/小时估算','无新增租卡费；已有硬件成本仍存在'],['优先适用','不希望云端训练、愿意先做轻量工程','需要隔离、快试、多轮对比','能安排空闲窗口、希望利用已有机器']])
a('<div class="note"><strong>“足够训练”不等于“数据足够达到99%”。</strong>本机此前验证码测试的困难包括中文、彩色任务、扭曲和低清。GPU可加速训练，不能替代人工真值、补齐稀有字，也不能自动解决颜色筛选。</div>');end()
h(2,'已知资源与本次只读检查')
a('<h3>你的Mac</h3>')
table(['项目','判断'],[['M4、32GB统一内存、macOS15.7.3','适合小模型；系统满足本文选用PyTorch 2.15的macOS15要求。必须使用arm64 Python，MPS通过真实前向与反向测试后才启用。'],['剩余34GB磁盘','可以做第一轮，但训练项目预算先控制在8GB内，剩余空间降到20GB就暂停写入。首次安装Python或命令行工具的空间另核算。'],['MacBook Air被动散热','接电、开盖、放在硬质通风台面；长训练以持续测速为准，不能用开头几秒的速度估全天。'],['电池循环112次、当前未充满','这两项本身不是训练禁用条件；接电使用，电池健康以系统状态为准。显示器分辨率、固件号和开机时长不是OCR训练能力的核心指标。']])
p('软件兼容性按最新的对应版本判断。','当前核查的PyTorch 2.15要求Python3.11以上、MPS要求macOS15以上；2.14已加入MPS原生CTC损失前向与反向。因此不能照抄“Mac上CTC永远只能用CPU”的旧结论，但仍需要检验选定网络和数据长度。'+ref('release')+ref('ctc')+ref('mps'))
a('<h3>截图中的租用实例</h3>')
p('截图配置足以作为单卡训练实例。','RTX4090 24GB、CPU15核、内存60GB、数据盘100GB、¥1.57/小时。截图中的330 FLOPS宣传字段不能用于推算训练速度；“免费5小时”、计费粒度、关机后磁盘费及流量费尚未向平台核实，预算暂按全额计费。')
a('<h3>当前SSH服务器</h3>')
p('实际资源明显超过小模型训练需求。',f'只读快照时间：{html.escape(obs["observed_at"])}。64逻辑CPU、系统内存约251GiB，观察时可用约{obs["server_ram_available_gib"]:.1f}GiB。GPU上报每张49140MiB，约48GiB，以本机nvidia-smi为准；不同于租卡截图的24GB标准配置。')
table(['物理GPU编号','观察时已用/MiB','观察时空闲/MiB','适用判断'],[['0','33245','15266','已有模型；不是本轮首选训练卡'],['1','43685','4817','余量较小，不作为训练卡'],['2','14388','34123','单卡训练候选，仍有已有模型，须先明确窗口'],['3','37752','10759','已有OCR服务所在卡，本方案避开']])
p('瞬时利用率0%不代表整张卡空闲。','已有模型已占显存，训练可能与后续请求争用计算、显存带宽和PCIe；仅绑定GPU编号或设置显存额度，都不能保证服务延迟不受影响。因此当前服务器方案有资源与服务监测门槛。');end()
h(3,'先选清楚模型路线，避免把训练和微调混在一起')
a('<h3>GPU首选：微调已有中文识别模型</h3>')
p('优先用PP-OCRv5_mobile_rec的可训练预训练权重做领域适配。','保留原始字表和识别头，学习验证码的字体、间距、干扰和噪声；输入已是验证码小图，先把整张图作为一条文本行识别，不先训练检测器。使用官方训练权重，不将现有服务目录里的推理导出模型或ONNX文件直接当成可继续优化的训练checkpoint。'+ref('pp'))
p('先做“跳过检测器”的基线，再决定训练收益。','此前普通PP-OCR是检测＋识别服务，低整串命中未证明识别器本身在整张验证码上也完全无效。把现有未微调识别器直接读完整验证码、再测试按色预处理，建立当前盲标集上的真实起点；如果低成本配置已经改善，应保留它。')
p('颜色能力在第一阶段用明确的流水线实现。','对标注后的RGB副本生成原图及目标色过滤图；目标色图的标签只包含该颜色的字符，按原始左右顺序排列。过滤逻辑和参数仅在训练/验证集选择，并与权重一起发布。过滤丢失笔画、背景同色和深色描边都要列入错误分类，不能把过滤结果当成无误真值。')
p('不强行用微调弥补完全丢失的信息。','若按色过滤经常破坏笔画，则进入第二阶段：PyTorch颜色条件识别或字符定位＋颜色分类；不要靠模型猜回已不存在的笔画。首版在无法确认目标字符存在、过滤后疑似空白或目标色判断不确定时，一律返回needs_review，不把过滤图为空自动当作真实空答案。空目标色样本不直接塞给会过滤空标签的Paddle多头训练器；后续若要自动返回空答案，存在性判断须单独训练并验收。')
a('<h3>Mac首选：独立的PyTorch颜色条件小模型</h3>')
p('建议模型为RGB特征网络＋序列编码＋CTC，规模目标约3–8M参数。','读取RGB图像，并输入red/blue/black/yellow/all之一的任务条件；条件嵌入与序列特征结合，直接输出所要求的子串。这样可学习颜色任务，避免将两个独立CTC头各自解码后按长度硬凑字符与颜色。该结构是设计建议，参数量与算子支持要在实现时实际统计。')
p('只有确实加载匹配的预训练权重，才称为微调。','本地ticket-captcha旧训练网络约6.94M参数，但目前没有可用的已训练导出权重；不能直接把旧Paddle权重名改成PyTorch权重。未取得匹配结构和字表的权重时，Mac路线属于从头训练专用小模型，中文样本效率可能低于有预训练基础的GPU路线。')
p('现成工具并不自动等于M4 GPU支持。','dddd_trainer官方说明仍是NVIDIA训练、macOS仅CPU；可作为CPU候选或参考，但不能承诺不改代码就使用MPS。大文档VLM的LoRA不是首轮首选：本任务短串、颜色要求明确，先验证小模型更容易定位问题和控制资源。'+ref('dddd'))
a('<div class="flow">共同数据与人工真值 → 冻结训练/验证/测试划分 → A：Mac轻量模型，或 B/C：同一PP-OCR识别器微调 → 相同业务验收 → CPU独立端口旁路服务</div>');end()
h(4,'三套方案共用的数据、标注与验收集')
p('现有原图数量够做工程验证，但尚不是可训练数据集。',f'只读检查看到{obs["raw_png_files"]}个PNG文件，目录仍在继续增长，未发现配套JSON标注。颜色前缀分布：{html.escape(str(obs["filename_prefix_counts"]))}。前缀表示页面请求的颜色，不能据此推断图片中只存在该颜色；应在逐字标注后重新统计实际颜色、文字和组合覆盖。')
p('冻结副本，不操作原目录。','从dataset/origin与origin-slow复制到自己的data/incoming子目录，保留来源路径和原文件名；验证PNG可解码后计算SHA-256。先精确去重，再把近重复、同批次高度相似图片分组。原采集程序继续运行也可以，训练只使用已经冻结的manifest，不停止别人的下载器。')
p('每张图片至少标注完整字符和逐字颜色。','按视觉左右顺序录入，保存原始任务颜色；有歧义字符记录ambiguous，不硬猜。建议先盲标，模型输出只能在训练集标注校对阶段作为辅助；最终测试标签由人工独立确认。中文、英文字母大小写、I/l/1、O/0等需要明确规则。')
code('''{"image":"images/000001.png","sha256":"...",
 "text":"税A7票B9",
 "char_colors":["red","black","blue","red","yellow","black"],
 "requested_color":"red","target_text":"税票",
 "status":"verified","group_id":"capture-group-001"}''')
p('标签校验有明确的不变量。','必须满足len(text)==len(char_colors)，逐字颜色只允许red/blue/black/yellow；target_text必须严格等于按requested_color筛选出的字符子串，左右顺序不变。ambiguous样本单独保留，默认不进入监督训练和主验收分母；报告其数量与比例，不能把大量难例排除后只展示乐观成绩。')
p('划分必须在生成过滤图和增强图之前进行。','建议按原始图片分组划分70%训练、10%验证、20%测试；同一图不同颜色查询、缩放图、合成变体必须留在同一分组。固定随机种子和列表哈希，再做训练增强。合成图只进入训练集，不能替代真实验收。')
p('先标少量验证流程，再补齐覆盖。','先用200–300张完成格式、解码、颜色派生和基线闭环；随后将可用真值扩展到约1,000–2,000张或更多。这个数量是工程起步量，不能证明3000个中文字符都有足够样本。按字符频次、颜色组合和错误类别补样，不用固定总量替代覆盖检查。')
p('少数颜色必须单独报告，不能被多数样本掩盖。','建议后续独立测试集每种原始任务色能有30–50张以上真实图作为起点；样本不足时只说明观察结果，不能声明该颜色已稳定。黄色前缀在当前扫描中仅约10张，标注后要区分“黄色任务不足”和“黄色字符覆盖不足”。')
p('人工标注通常比算力更耗时间。','1,000张若平均20–60秒/张，纯标注约5.6–16.7小时，复杂中文和复核还会增加。按当前约1,300张量级，宜安排1–3个工作日的数据与复核工作；这不是GPU租用时间。');end()
h(5,'方案A：M4 Mac 32GB本地实施')
a('<h3>A1　独立目录与空间预算</h3>')
p('训练工程放在自己的目录，环境与系统隔离。','建议~/Projects/captcha-m4；使用独立venv和日志目录，不修改macOS系统Python，不安装CUDA，不把训练工程塞入原服务器服务环境。已有34GB空闲可先做小模型闭环；如首次安装工具超出预算，可用外置SSD承载数据和运行记录。')
table(['本地项目组成','首轮建议预算'],[['Python/训练依赖与venv','约2–4GB，具体以安装结果为准'],['数据副本、标签和小量增强','先限制在1GB内；增强尽量在线生成'],['权重、优化器、最佳/最新/恢复状态','先预留1–2GB，避免每步保留完整checkpoint'],['报告、预测、资源日志与少量缓存','约1GB预算；图片引用原始副本'],['合计控制与磁盘停止线','项目先控制在8GB内；可用空间低于20GB时暂停']])
p('先检查，再安装。','以下命令供Mac本地终端使用；未由本轮替你执行。以已安装的原生arm64 Python3.11为例；如果只有Python3.12，可在核实arm64与依赖后使用。命令行工具仅在缺失且空间足够时安装，不需要完整Xcode。')
code('''uname -m
sw_vers
df -h "$HOME"
xcode-select -p
python3.11 -c 'import platform; print(platform.machine())'

mkdir -p "$HOME/Projects/captcha-m4"
cd "$HOME/Projects/captcha-m4"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir "torch==2.15.0" pillow numpy pyyaml tqdm psutil
python -m pip freeze > requirements-lock.txt''')
a('<h3>A2　兼容性与资源小试</h3>')
p('MPS可用不等于训练已验证。','必须测试完整CNN/序列编码/CTC的前向、loss.backward和参数更新，再用32张训练图做过拟合检查。重点覆盖重复字符、不同长度、颜色条件及非法标签；loss和梯度必须有限。CPU与MPS的小样本计算作容差比较，失败时先查算子和标签，不立刻跑整夜。')
p('优先原生MPS，必要时明确回退。','本方案选用的新PyTorch已有原生CTC支持；若该具体网络仍报未实现或数值异常，可把CTC明确放CPU并保留跨设备梯度，或者整网CPU运行。回退要重新测速；不能把未验证的自动回退当成全部算子保证。数据统一float32，避免numpy默认float64进入MPS。'+ref('mps')+ref('flags'))
p('内存额度按MPS推荐工作集计算，不是简单乘32GB。','将MPS分配额度先控制到min(6GiB,推荐工作集×0.35)，再配合系统内存压力和CPU进程RSS观察。这个额度只约束MPS分配器，不是整个进程或整机的硬隔离；CPU/GPU共享物理内存，不能将两边观测简单相加。'+ref('mem'))
code('''# 环境安装后可执行的检查示例；不是训练脚本。
python - <<'PYTEST'
import platform, torch
assert platform.machine() == "arm64", "请使用原生arm64 Python"
print("torch:", torch.__version__)
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())
if torch.backends.mps.is_available():
    recommended = torch.mps.recommended_max_memory()
    budget = min(6 * 1024**3, int(0.35 * recommended))
    torch.mps.set_per_process_memory_fraction(budget / recommended)
    x = torch.randn(8, 16, device="mps", requires_grad=True)
    loss = x.square().mean()
    loss.backward()
    torch.mps.synchronize()
    print("基础反向检查通过；仍需验证实际OCR网络与CTC")
    print("MPS分配器额度GiB:", budget / 1024**3)
PYTEST''')
a('<h3>A3　起步训练参数与停止条件</h3>')
table(['参数','初始建议'],[['输入','保留RGB；等比例缩放和补边到64×192作为候选，先确认字符不截断'],['网络','约3–8M参数的CNN＋序列模块＋颜色条件＋CTC；确切参数由实现统计'],['batch / loader','batch4起步，8稳定后再考虑16；num_workers=0，pin_memory=False'],['精度','先FP32；首轮不依赖混合精度或torch.compile'],['优化器/学习率','从头训练可从AdamW约1e-3候选起步；真正微调用更低LR，不能把同一LR套两种情形'],['训练上限','先20个epoch观察；允许扩至40–80个并早停，验证集10轮无提升就停止该配置'],['资源停止线','系统可用内存低于8GiB、内存压力持续黄/红、明显swap持续增长或进程RSS超过8GiB时保存并暂停'],['热与掉电处理','接电、开盖，保存恢复状态；持续吞吐明显下降时暂停或降低batch，恢复前重新估时']])
p('先做20–30分钟持续测速，不能只测第一步。','计时前后调用torch.mps.synchronize，丢弃预热；记录持续窗口的平均耗时、验证耗时与内存。MacBook Air是无风扇设计，持续训练的结果应使用后段稳定速度估算。保持开盖；caffeinate只能辅助避免空闲休眠，不承诺合盖后继续训练。'+ref('air'))
p('方案A的交付是可验证的小模型，不能提前承诺中文字覆盖。','若CPU/MPS兼容或从头训练的数据效率成为主要阻碍，保留已完成的标签和验收集，转方案B/C的预训练模型微调，不必重做数据。');end()
h(6,'方案B：租用截图中的24GB RTX 4090')
a('<h3>B1　租卡前把非GPU工作做完</h3>')
p('上传前应已完成数据冻结、标注和基线。','Mac准备dataset清单、train/val/test列表、字表映射和训练配置；租卡后只做环境验证、微调、评测和导出。不要在等待人工标注期间让GPU实例持续运行。仅上传验证码副本、标签和自己的工程，不上传原服务器的密钥、OSS配置或完整业务目录。')
p('选可运行的CUDA框架镜像，而不是先升级驱动。','首选平台已经验证的PaddlePaddle-GPU与PaddleOCR训练组合，记录镜像、驱动、CUDA运行时和代码提交。PyTorch环境不是Paddle训练环境；只有采用PyTorch备选路线时才选相应镜像。驱动与CUDA wheel匹配需要根据平台现状检查，不直接复制Mac的torch安装命令。'+ref('cuda'))
code('''# 以下在新租用的Linux实例内检查，不是在当前my-server里执行。
nvidia-smi
nproc
free -h
df -h .
python - <<'PYTEST'
import paddle
print("paddle:", paddle.__version__)
print("CUDA build:", paddle.is_compiled_with_cuda())
assert paddle.is_compiled_with_cuda(), "需要GPU版本的Paddle环境"
paddle.set_device("gpu:0")
x = paddle.randn([4, 16])
x.stop_gradient = False
loss = (x * x).mean()
loss.backward()
print("基础GPU反向检查完成；仍需实际OCR小试")
PYTEST''')
a('<h3>B2　微调配置</h3>')
p('复用官方v5 mobile训练结构，使用独立配置副本。','首先固定代码提交并下载匹配的可训练预训练权重；核对加载日志中未匹配层和识别头，保留原字表顺序。标注中出现字表外字符时明确报错和统计；不能重排或缩小字表却仍宣称完整继承原分类头。'+ref('pp')+ref('ppconfig'))
p('B/C实施前须生成可复核的版本与权重锁定表。','至少记录Python版本、PaddlePaddle-GPU版本及CUDA构建、宿主驱动、PaddleOCR提交SHA、官方训练权重URL与SHA-256、字表路径与SHA-256、训练配置路径及副本、输入/解码规范。组合通过实际前后向、加载覆盖及短步训练后才标记为已验证；任一项缺失就停在环境准备阶段，不进入长训练。本文尚未替新GPU训练环境完成这一步。')
table(['配置项','建议与核验'],[['任务输入','验证码整体作为一行；先原图文字，再按色过滤图；已知ROI，首轮不训检测器'],['尺寸与字表','先沿用官方识别器的3×48×320及原字表，预处理训练/导出/服务一致'],['batch','8起步→16→32；只有内存和吞吐实测允许才增大，不照抄128'],['必须同步改的项','sampler.first_bs、训练batch、验证batch、多尺度采样器、num_workers及distributed设置'],['并行','单卡、distributed=false；无需四卡launch；loader从2个worker起步'],['学习率','预训练微调从1e-5～5e-5候选起步，验证后调整，不直接套从头训练学习率'],['训练与增强','先20～30epoch；必要时50～80epoch并早停。禁用改变目标颜色语义的hue抖动、随机通道交换和切掉字符的裁剪'],['显存预算','24GB卡先以12GB以内为工程预算，保留余量；超过则减batch，不将24GB全部吃满'],['精度','先FP32验证；再比较AMP，CTC相关log-softmax/loss保持数值稳定'],['磁盘','100GB数据盘首轮预算10–25GB，环境、权重、报告分目录；不产生海量离线增强图']])
p('官方默认训练配置不适合原样用于小样本。','默认多尺度、batch128、多个worker与多头损失都要逐项检查；样本少时drop_last可能造成有效数据被大量丢弃。小试必须确认每轮实际读取的图片数、更新步数、验证频率和非空标签数，而不是只看程序没有报错。')
a('<h3>B3　运行、预算与退出</h3>')
p('先跑短小试，再决定是否继续计费。','先完成100～300步真实数据训练，检查预训练加载、CTC/NRTR标签、梯度和小样本过拟合，再用固定轮数比较验证集。最多保留必要的最佳、最新和恢复状态；每轮预测、指标、资源日志及失败记录全部保留。')
p('下载核验后再关闭实例。','将权重、字表、预处理配置、完整评测结果和恢复状态下载到Mac，核对SHA-256并在CPU上试加载；然后在租用平台确认实例已停止计费。暂停训练进程或退出SSH不等于实例停止计费，磁盘保留费按平台条款另计。')
p('首轮可预留8–16个租用小时作为工程预算。','包含配置、下载、短试、多轮训练、评测和打包，不是已经测得的训练耗时。按截图价格约¥12.56–25.12，人工、流量、存储等另计；免费5小时暂不抵扣。该预算能否完成所需质量，取决于标签、训练曲线和失败样本迭代。');end()
h(7,'方案C：当前四卡SSH服务器')
p('配置够用，而且无需新增租卡费。','优先沿用方案B的预训练模型、冻结数据与训练配置，只改变资源预算和运行环境。先使用独立目录与环境；原有OCR容器、模型缓存、端口、数据库及下载器均保持原状。所有产物写入自己的captcha-training工作目录。')
a('<h3>C1　资源选择与准入</h3>')
p('GPU2是当前快照下的候选，不是已分配的独占卡。','它上报约34,123MiB空闲，但仍有14,388MiB常驻占用。开始前重新检查进程、显存和服务状态，确认训练窗口；如果现有业务会在同卡突发运行，且要求严格零竞争，改用独立租卡。显存限制只能减少OOM风险，不能隔离算力和带宽。')
table(['项目','保守起步建议'],[['GPU','只暴露物理GPU2；进程内它通常显示为gpu:0，不可误用宿主GPU0'],['batch','4→8，必要时再16；验证也小batch'],['自有CPU和内存','先4个CPU核心、进程/容器RAM上限16GiB、loader0～2，不动其他进程优先级'],['自有显存','先以6GiB左右的观测预算、8GiB框架额度为上限建议；实施时实际验证限制生效'],['整卡余量','候选GPU剩余显存低于12GiB或其他任务显存明显增长时暂停；不能等到卡上OOM'],['系统余量','整机可用RAM低于32GiB时暂停自己的任务'],['日志/磁盘','仅写自己的目录；限速复制与压缩，不扫描或清理其他业务数据'],['服务停止线','已有服务出现错误、重启，或只读请求延迟持续恶化约20%时保存并停止自己的训练']])
p('隔离目录和容器仍需要监测。','可以新建仅绑定选定GPU的训练容器并限制CPU/RAM，或者新建venv后由外部监控约束自有进程。Docker的memory参数不等于GPU显存额度；Paddle的auto_growth是分配策略，也不是限额。框架限额之外的驱动/库开销仍要按进程观测。')
p('Paddle可配置进程分配额度，但需在实施版本上验证。','源码存在FLAGS_gpu_memory_limit_mb，用于框架可分配显存的上限。建议在短试中核实flags读取值与实际显存，结合独立进程监测，不把它包装成整机硬隔离，也不在生产服务容器里设置这些环境变量。'+ref('ppmem'))
code('''# 仅示意未来“自己的训练进程”的环境，不在现有服务里执行。
# 训练工程、数据和配置尚未在本轮创建，以下不是可直接启动的命令。
CUDA_VISIBLE_DEVICES=2
FLAGS_allocator_strategy=auto_growth
FLAGS_gpu_memory_limit_mb=8192
OMP_NUM_THREADS=2''')
a('<h3>C2　保护已有服务的执行顺序</h3>')
p('先记录状态和低频基线，再训练。','记录相关容器ID、启动时间、重启计数、健康状态和GPU进程；选用既有只读健康/合成输入做少量串行延迟基线。若GPU2上的业务缺少可观察指标，不承诺已证明零影响，可先做CPU准备，GPU训练转独立窗口或租卡。')
p('短试和正式训练只允许终止自己的进程。','先100～300步，持续监测自己的PID显存、整卡余量、CPU、RAM和既有服务。遇到阈值或错误时先保存自己的恢复状态，再停止自己的训练进程/容器；不得kill既有GPU模型、重启Docker或停止原服务来腾空间。')
p('结束后核验原状。','自有训练进程退出应释放GPU显存；比较已有服务ID、启动时间、重启计数和健康结果，并记录差异。新建的临时训练容器用完关闭；原本运行的服务继续运行。没有窗口时改租卡，而不是强行挤入“看起来空闲”的显存。')
a('<h3>C3　当前服务器的低风险备选</h3>')
p('CPU可以先完成数据处理、基线和小模型工程验证。','用自己的环境限制为4个核心、少量worker，开展标签校验、分割清单、CPU推理和短步训练。它不争用GPU，但仍会消耗CPU与IO，因此也需观察已有服务。完整CPU训练耗时要另测，不能拿GPU估时直接替代。');end()
h(8,'训练流程、验收和失败处理')
a('<h3>由简单到复杂的五个阶段</h3>')
table(['阶段','内容','继续条件'],[['①数据/代码自检','字表、标签长度、颜色映射、重复图、分组划分、空标签处理、decode和恢复状态','异常样本有明细；无训练/测试泄漏'],['②32图与小批次检查','先全部字符识别，确认loss下降；检查重复字符CTC合并、blank处理和梯度','能对小样本明显过拟合；否则查标签/预处理/网络，不直接长训'],['③当前盲标基线','现有最强基线、跳过检测的识别器、固定颜色过滤各自测同一验证集','得到可追溯起点；不把此前31张历史成绩当新集起点'],['④首轮训练与消融','原图文字适配、按色适配、必要时颜色条件网络；每次只改一类因素','验证集有提升，早停与资源曲线合理'],['⑤冻结候选并验收','同一独立测试集评估；CPU部署前后输出一致性、低频串行服务测试','业务指标优于基线，记录全部失败和不确定样本']])
p('颜色与文字增强必须保留标签语义。','训练可使用轻微旋转、缩放、噪点、亮度和不截断字符的平移；不能对红字改成蓝字却保持原标签。按色副本、全图副本和所有增强都留在训练图原有分组。CTC还需保证输出时间步足以表示标签及相邻重复，发现不满足要报错而不是用zero_infinity悄悄掩盖。')
p('评测以最终业务答案为主。','分别报告全部字符整串命中、最终指定颜色子串整串命中、字符错误率、颜色分组、中文/英数/混合分组、空目标色情形和字表外字符。大小写规则按真实业务固定；若业务未明确，严格结果为主，忽略大小写只作附表。空答案不能大比例加入后把准确率做高。')
p('首轮目标是证明比现有基线更好，而不是先承诺99%。','在同一独立集上体现明确增益，并确认少数颜色不退化；可将最终颜色答案90%作为旁路试用目标建议，达不到就保持人工处理并继续补样。这不是交付保证。是否需要95%或99%由业务容错决定，几百张测试也不足以严谨证明极高可靠性。')
p('低置信度要有拒识和人工复核。','模型softmax值不能直接当作正确概率；阈值在验证集校准，同时报告接受覆盖率和接受样本准确率。对无法确认的输出返回needs_review；结果中附模型版本与预处理版本，不能把空输出、异常长串或未知字符悄悄改成成功。')
p('资源异常优先保护原有服务和已有检查点。','在达到预警线时保存并暂停；如果已经出现OOM或CUDA上下文异常，不强行继续优化，也不清理其他任务显存。终止自己的训练，使用上一次完整、原子写入并带校验的checkpoint恢复；降低batch或调整运行地点后重新短试。')
p('每轮试验都保留证据。','保存数据版本、字表hash、配置、随机种子、环境lock、预训练来源/校验值、加载缺失层、优化器与恢复状态、训练曲线、每图预测、资源采样、终止原因和测试报告。保留有限数量的模型状态以控制空间，但所有指标、预测和错误记录归档；磁盘不足时暂停，不自动删除别人的文件。');end()
h(9,'工期、租金与估时方法')
p('先把人工工时、模型运行时间和租用计费时间分开。','此前所说1–2天是数据准备后可比较实验版本的量级，不是从未标注数据直接保证中文、多色验证码稳定交付。Mac迁移开发、人工复核和多个失败类别都可能延长工期。下表是规划预算，没有在你的M4或新租用实例上测过训练速度。')
table(['工作项','规划量级','影响因素'],[['数据冻结与标注规范','半天左右','已有工具和原始标签情况'],['约1000张标签与复核','1–3个工作日','中文难度、逐字颜色、歧义比例；可与环境准备并行'],['A：Mac训练工程＋兼容小试','约1–2个工作日','MPS网络算子、原Paddle工程迁移、是否有匹配权重'],['A：首轮训练与评测','先留半天至一天机器时间，按持续测速更新','样本数、模型、epoch、回退、温度；不是承诺时长'],['B：租卡首轮工程运行','先预算8–16个计费小时','已完成标注后再开实例，包含环境/训练/验证/导出'],['C：现有服务器首轮','可用窗口内安排半天至一天的工程运行预算','算力本身够，受共享负载与暂停条件影响'],['第一版可比结果','GPU路线数据就绪后约1–2天；Mac路线可能更长','不等于已达到90%或99%'],['稳定性与补样迭代','先按3–7天或更久安排','与真实难例、中文字覆盖和目标质量有关']])
p('实际运行时间用同步后的持续步速估算。','T≈ceil(N训练任务数/B有效batch)×epoch×单步耗时＋验证/导出时间。按色派生会增加训练任务数，但不会增加独立原图数；使用梯度累积时分清microbatch步数和优化器更新步数。MPS/CUDA计时需要同步，先去掉预热并采用后段稳定速度。')
p('举例仅用于理解公式。','若是1,000个训练任务、batch8、50轮，则约6,250个训练步；假设实测每步1秒，纯步时约1.74小时，还需验证、保存和波动余量。这里的1秒是假设，不能当作M4或4090的实测数据，也不据此承诺某个倍数加速。')
a('<h3>按截图¥1.57/小时计算的租卡GPU费用</h3>')
table(['计费小时','不扣优惠的GPU费'],[[str(x)+'小时',f'¥{x*1.57:.2f}'] for x in [4,8,12,16,24]])
p('免费时长先当潜在优惠，不写进最低预算。','只有平台确认资格、适用实例、有效期和计费抵扣方式后，才计算折扣。人工、存储、镜像下载、网络或关机保盘等费用不包含在上表；用户截图没有提供完整平台条款。');end()
h(10,'保持原有服务的部署、迁移与回退')
p('训练与线上推理解耦。','模型训练完成后优先导出CPU可运行版本；你提到系统只有几个人使用，首轮没有必要让新的验证码推理再常驻占用GPU。Paddle模型带推理导出目录，PyTorch路线先交付state_dict＋代码，再按实际算子选择ONNX或其他导出；每种导出必须验证输出和字表一致。')
p('新接口先旁路，不替换原接口。','新服务只绑定已确认未占用的本机地址和端口，不假定某个固定端口空闲；使用自己的环境/容器、权重目录和日志目录。先由测试脚本调用，原业务继续调用旧服务。通过同输入回放比较后，再决定是否让业务切换。')
p('将预处理视为模型的一部分交付。','随权重保存色彩过滤、缩放/补边、归一化、字表、CTC解码和版本清单。CPU导出模型如果文字正确但颜色逻辑不同，也不能算迁移成功。候选模型与旧模型均保留，业务切换通过配置完成，回退时只恢复调用地址。')
p('无需为本轮改动原服务的依赖或权重。','不覆盖已运行OCR容器内的模型，不升级原环境的Paddle/TensorFlow/ONNX包，不重启原服务腾显存。租卡实例和临时训练容器训练结束关闭；原本运行的服务维持原状。全部报告和数据副本仍按自己的目录保存。');end()
h(11,'目录、交付清单与官方依据')
a('<h3>建议工程目录（设计，尚未生成训练代码）</h3>')
code('''captcha-training/
  data/incoming/          # 原始文件副本与来源
  data/images/            # 经核验的冻结图
  data/labels.jsonl       # 人工字符与颜色真值
  data/splits/            # 按原图分组的train/val/test
  configs/               # Mac/CUDA/共享服务器各自参数
  src/                   # 待实现的预处理、训练、解码和推理
  tests/                 # 标签/颜色/重复字符/恢复/导出一致性
  runs/<run-id>/          # 每轮配置、指标、逐图预测和资源日志
  models/<version>/      # 训练与CPU推理版本、字表、校验值
  reports/               # 每轮对比报告
  environment-lock/      # 各环境独立版本记录''')
p('交付应让下一次训练可以复现。','至少包括可运行工程、数据快照清单、人工标签、独立测试划分、三种设备配置、基线结果、候选权重、完整报告、CPU推理包、API接口说明和回退步骤。方案A/B/C可以共享数据与评测；B/C应尽量使用同一训练结构与版本。A若采用不同结构，应标明是另一模型，不能将平台差异与模型差异混为因果结论。')
p('本轮只交付方案与资源观察，没有开始训练。','没有在Mac安装包，没有租实例，没有在当前服务器占用GPU做训练；原始采集目录和现有服务未被修改。实际实施前先完成本文数据真值和资源准入步骤。')
a('<h3>官方资料（检索日期2026年11月30日）</h3>')
table(['资料','用于确认'],[[ref(k),{'mps':'MPS设备、float32/float64边界','release':'Python和macOS版本条件','ctc':'当前CTC支持，不沿用过时假设','mem':'分配额度基于推荐工作集，不是总物理内存','flags':'回退与watermark含义','pp':'可训练预训练权重与训练/评估/导出流程','ppconfig':'多头、采样器、batch、字表及默认参数','ppmem':'框架分配器额度；实际版本需核实','dddd':'现成工具的Mac CPU限制','cuda':'驱动与CUDA兼容，不混装环境','air':'被动散热结构'}[k]] for k in R])
a('<p><a href="observations.json">当前服务器只读观察JSON</a> · <a href="references.json">来源链接登记</a></p>');end();a('</main></body></html>')
(Q/'验证码模型增强_三套完整方案.html').write_text(''.join(out),encoding='utf-8');(Q/'references.json').write_text(json.dumps({k:{'title':t,'url':u,'accessed':'2026-11-30'} for k,(t,u) in R.items()},ensure_ascii=False,indent=2));print('wrote',Q/'验证码模型增强_三套完整方案.html')
