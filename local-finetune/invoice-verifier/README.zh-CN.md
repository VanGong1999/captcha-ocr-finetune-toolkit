# 本地发票查验入口与验证码测速

默认只在本机校验输入，不打开官网、不获取验证码、不提交发票。真实发票、PDF、CSV、配置和会话数据应放在本机 `private/` 或仓库外；此目录的公开样例全部是虚构内容。程序不上传 GitHub/Hugging Face，也不把发票字段、输入路径、私有别名或会话 token 写入结果/日志。

**当前能力边界：** 本地验证码推理、CLI/CSV/HTTP入口和测速已通过离线测试。官网 UI driver 依据留存的公开 JS 编写，2026-12-06只读官网首页已核实四字段、验证码输入、图片和唯一查验按钮（未填字段/获取验证码/提交），但动态提示节点初始不存在，随后已完成一次获授权的真实网站传输测试（1次取码、1次查验POST，不重试），响应未分类；尚未完成真伪结论验收。官网成功/真伪结果的完整语义映射尚未审阅，未知响应一律 `requires_manual_review`、`authenticity: null`。现有明确官网负例仅覆盖验证码错误。不能把模型的验证码答案或“按钮已点击”当成发票真实。PDF发票自动字段抽取不在本模块中，先整理为私有JSON/CSV。

## 准备环境与一键启动

使用已有、经过审核的 Python 3.12 环境；已测MPS环境见仓库主README。推理需要现有项目的 `torch / transformers / numpy / opencv` 及 `local-finetune/scripts` 依赖；官网模式还需要已安装的 Playwright 和 Chromium。脚本不会自动安装、下载依赖/模型/浏览器。`doctor` 只读检查依赖。

官网浏览器模式的可选依赖单独安装，保留原训练环境freeze：

```sh
# 在将要运行本工具的已激活Python环境中，仓库根目录执行
python -m pip install -r local-finetune/invoice-verifier/requirements.txt
python -m playwright install chromium
```

安装方式参照[官方说明](https://playwright.dev/python/docs/intro)。本机可选依赖已安装并通过空白页及禁止业务请求的官网空表单启动检查；没有填写发票、取验证码或查询，不能当作真伪验收。`doctor`确认模块存在，也不代表已安装匹配浏览器或已核定官网协议。

复制 `config.example.json` 到 `config.local.json`，填写本机模型目录、匹配该模型的 pipeline JSON、device（`cpu`/`mps`/`cuda`）。可使用已发布的[最佳HF模型](https://huggingface.co/gong0907/tax-invoice-captcha-ocr)下载目录，并使用同目录的 `pipeline-config.json`。模型必须已经下载；加载始终 `local_files_only=True`。仓库外部署时，在配置中补充 `scripts` 指向本项目推理脚本目录，不需训练数据。

```sh
./run.sh doctor
./run.sh                     # 默认启动 http://127.0.0.1:8765
```

macOS 可双击 `启动本地验真.command`；Linux 使用 `./run.sh`；Windows 使用 `run.cmd`（默认 `py -3`）。可用环境变量 `INVOICE_VERIFIER_PYTHON` 指定解释器，`INVOICE_VERIFIER_CONFIG` 指定本机配置。`INVOICE_VERIFIER_MODEL` / `INVOICE_VERIFIER_PIPELINE_CONFIG` / `INVOICE_VERIFIER_DEVICE` 可覆盖配置。Unix启动器按显式解释器变量、原本机local-finetune/.venv-mps-full-data、仓库根.venv、仓库根.venv-mps的顺序发现环境，最后才使用python3，支持包含空格的路径。Windows入口仍需显式配置解释器或安装到其py -3环境；Windows未做运行验证。停止服务按 Ctrl+C。没有模型配置时，服务仍可进行发票字段 dry-run，验证码接口会报告未配置。

## 单张发票与 CSV 批量

私有 JSON 的四个值全部用字符串，保留前导零。也接受现有 `real-blind-capture-fixture-v1` 文件的 `invoice` 对象，不输出其 alias。下面仅为虚构格式：

```json
{"InvCode":"000000000000","InvNum":"00000000","InvDate":"20260101","InvCheckCode":"000000"}
```

`InvCheckCode` 填网站要求的完整校验码或金额，driver 会在官网标签为校验码时取后6位。数电发票的20位 `InvNum` 要求 `InvCode` 为空；8位号码仍要求10或12位代码；能否完成官网操作还取决于当时表单及已审阅省级端点。

```sh
./run.sh verify --invoice /private/path/invoice.private.json
./run.sh batch --csv /private/path/invoices.private.csv --interval 75
```

CSV 首行必须严格为 `InvCode,InvNum,InvDate,InvCheckCode`。默认输出只有行号、字段检查状态，不回显发票。真实批量默认在上次尝试结束后等待75秒，最低60秒（建议60–90秒低频）；dry-run不等待。不同driver实例的官网尝试使用同一进程锁，并在前次网站尝试结束后至少等待60秒（默认75秒）。取码、推理、当前挑战的查验提交作为一个连续尝试，验证码到当前提交之间不人为等待。触发频率限制、未知响应、验证码错误、网络问题即停，不自动刷新验证码、不重试。

官网真实提交必须同时提供 `--submit` 和独立审阅过的 `--official-profile`；否则返回 `official_adapter_unavailable` 并且不联网。`official-profile.example.json` 的 `reviewed:false` 故意不能直接运行。示例省级完整URL由留存公开JS的端点路径与已观察到的广东验证码origin组合，**查询URL尚未通过实际请求确认**，必须先审阅。不得因为样例存在就改成 `true`。其他省份需单独核实精确URL。

```sh
# 仅在已审阅端点、确认当前操作获得授权后执行；此命令会向官网发送私有发票字段。
./run.sh verify --invoice /private/path/invoice.private.json \
  --submit --official-profile /private/path/official-profile.private.json --headed
```

driver 使用普通 Playwright，通过官网表单和JS处理协议，不伪造加密POST。独立网络策略最多放行1次验证码POST、1次显式查验POST，只允许精确审阅的HTTPS主机、有效端口和路径；业务端点仅接受无查询串或官网单个ASCII数字`t`时间戳参数，拒绝额外/重复参数、凭据和片段。仅放行官网静态资源；整个网站尝试持有进程共享锁，限流会锁存到当前进程，后续排队尝试不会再联网（需要人工处理，脚本不自动重启/重试）；与验证码采集器完全分开，不修改采集器白名单。网站变化、额外端点、弹窗、图片/提示不匹配即停，未知结果保留人工复核状态。任何终止会先锁存停止；之后的GET、验证码/查验POST及OPTIONS均拒绝，关闭浏览器时的排队请求不能消耗剩余预算或改写结果。收到验证码响应后，有界等待同一PNG字节和可解析且匹配的提示渲染完成；错配、超时或迟到匹配都不进入OCR/查询。不会保存页面截图、响应原文、发票字段或会话。返回 `driver_live_validated:false` 表示尚无本driver真实验证证据。

## 单张验证码与本地 HTTP API

```sh
./run.sh captcha --image /private/path/captcha.png --prompt '请输入验证码图片中红色文字'
./run.sh serve --host 127.0.0.1 --port 8765
curl http://127.0.0.1:8765/health
```

`POST /v1/captcha` 接受 `{"image_base64":"<PNG或JPEG的base64，不含data前缀>","prompt":"请输入验证码文字"}`，返回验证码建议、分阶段耗时；永远不返回真伪结论。`POST /v1/invoice` 接受 `{"invoice":{四个字段}}`，仅支持 dry-run。HTTP 不允许提交官网，避免后台服务意外传送私有发票；真实提交使用上面的显式本地CLI。网站等待锁不会影响本地验证码推理或离线测速。API不接受磁盘路径，仅绑定127.0.0.1，拒绝带网页Origin的请求，不写访问日志，不支持远程暴露。

## 测速（只用合成图或显式 VAL）

```sh
./run.sh benchmark --source synthetic --samples 32 --batch-size 1 --warmup 3 --repeats 10
./run.sh benchmark --source synthetic --samples 32 --batch-size 8 --warmup 3 --repeats 10
# 保存结果时全局选项 --output 要放在子命令之前
python3 invoice_verifier.py --model /path/model --pipeline-config /path/pipeline.json \
  --device cpu --output /private/path/bench.json benchmark --source synthetic --batch-size 8
```

VAL测试需提供专用manifest，例如 `{"split":"val","items":[{"image":"relative/captcha.png","prompt":"请输入验证码文字"}]}`，图像路径相对manifest。执行 `./run.sh benchmark --source val --manifest /private/path/val-benchmark.json`。不会自动查找训练或最终TEST数据，也不在测速中挑模型/优化参数。

报告记录模型权重/pipeline SHA-256、Torch版本、CPU数、线程数，并区分模型冷启动（含imports、权重加载、摘要计算、device迁移）、图像解码/预处理、设备同步后的模型推理、后处理、完整验证码流水线；记录批大小、设备、样本数、均值/p50/p95、批延迟、吞吐。`phase_ms_per_image` 是整批耗时除图像数，不能解读为每个单请求的独立延迟。彩色提示会产生两视图，批中真实视图数随提示变化。合成图目前为黑色数字、全部文字提示，只能代表这一负载；不衡量识别准确率。磁盘读图和合成图生成在计时外，PNG解码在计时内。冷启动记录单次结果，不声称冷启动分位数。

官网速度与模型速度分开：只有一次已授权真实官网操作结束后，driver返回 `open_fill_captcha_ms`、`captcha_pipeline_ms`、`official_submit_response_ms`、`end_to_end_ms`。没有真实运行就不生成官网测速数字；不要把网络等待混进模型推理吞吐。

## 离线验证

```sh
python3 -m unittest discover -s tests -v
```

当前完整离线套件50项测试通过，其中官网driver为26个test methods、Unix启动脚本为5项真实脚本执行测试；覆盖终止后的排队请求、渲染延迟、错配与超时。测试不联网，使用虚构发票和内存图像数据；这些不是50次真实发票查验。源码和样例可公开；`config.local.json`、`private/`、`*.private.json`、`*.private.csv`、`reports/` 已在本目录忽略，但公开前仍需审查实际打包清单。
