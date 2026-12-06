# 公开源码与资料范围 / Public source scope

本仓库保留自己的OCR工具、测试、文档生成器、历史Python操作快照、历史审核HTML源码和启动脚本。完整原件与中间文件继续留在本地。当前README和中英文经验报告代表本轮结果；历史生成器、before源码及旧实验脚本是参考材料，不能批量执行。

Own OCR tools, tests, document builders, historical Python operational snapshots, annotation HTML source and launchers are retained. Original and intermediate files remain local. Current READMEs and bilingual reports describe this run; historical builders, before-snapshots and old operational scripts are reference material, not a batch of commands to execute.

| 内容 / Content | 去向 / Location |
|---|---|
| 模型权重、真实/合成图片与标签、历史数据集 / Model weights, images, labels and dataset history | Hugging Face，见README / HF links in README |
| 工具源码、测试、当前中英文文档、两张合成UI截图 / Own source, tests, current bilingual docs and two synthetic UI screenshots | GitHub |
| 私密票据、原HTTP/session、凭据和服务器连接信息 / Private invoices, HTTP sessions, credentials and server connection details | 仅本地，不公开 / Local only |
| 生成的PDF、旧含图/数据HTML报告、预览重复文件 / Generated PDFs, older data-bearing HTML reports and duplicate previews | 本地保留；公开当前Markdown及生成源码 / Retained locally; current Markdown and builder source are public |
| 第三方网站JS提取片段 / Extracted third-party website JS | 本地研究捕获，不当作本工具源码重新发布 / Local research captures, not republished as own source |
| PaddleOCR完整依赖源码 / Full PaddleOCR dependency source | 按固定上游revision获取；保留fetch工具、源树清单及许可 / Fetch at the pinned upstream revision; fetch tool, tree manifest and license retained |

## 公共启动脚本 / Portable public launchers

五个精确启动脚本的**公共副本**使用显式环境变量，替代本机默认路径。原始source SHA与转换记录见 [SAFE_SOURCE_OVERLAY_MANIFEST.json](SAFE_SOURCE_OVERLAY_MANIFEST.json)。自己的本地原件没有改写。模板转换前也会拒绝真实provider凭据与私密业务字段，没有全文件免检。

The public copies of five explicitly listed launchers use environment variables instead of machine-specific defaults. Source SHA and transformation records are in the linked manifest. Local originals were not rewritten. Actual provider credentials and private business fields are rejected before template generation; these files are not exempted from scanning.

当前 `start-labeling.command` 需要 `OCR_PROJECT_ROOT`（local-finetune目录）、`OCR_PYTHON`、`OCR_DATA` 和 `OCR_DICTIONARY`。夜间采集模板另需要 `OCR_PRIVATE_FIXTURE`、`OCR_COLLECTION_OUT`、`OCR_ANNOTATION_DATA`、`OCR_COLLECTION_LOG`。路径由使用者在本机配置；私密fixture与日志不能提交。采集模板不是此次发布时自动运行的任务。

The current annotation launcher requires those four `OCR_*` variables. The collection template additionally requires private-fixture, output, annotation-data and log variables listed above. Configure paths locally and keep fixtures/logs private. Publishing the template does not execute a collection job.
