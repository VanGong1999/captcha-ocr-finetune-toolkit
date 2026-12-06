"""Build a self-contained comparison page and a standard training-curve artifact."""
import argparse
import html
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--report-dir',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();report=json.loads((a.report_dir/'result.json').read_text())
    steps=[];losses=[];accuracies=[];current=0
    for line in (a.run/'console.log').read_text().splitlines():
        match=re.search(r'global_step: (\d+).*?, loss: ([\d.eE+-]+),',line)
        if match:current=int(match[1]);steps.append(current);losses.append(float(match[2]))
        metric=re.search(r'cur metric, acc: ([\d.eE+-]+)',line)
        if metric:accuracies.append((current,float(metric[1])))
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),constrained_layout=True)
    axes[0].plot(steps,losses,color='#2457a6');axes[0].set(xlabel='Optimizer step',ylabel='CTC + NRTR loss',title='Real-data training loss')
    if accuracies:axes[1].plot(*zip(*accuracies),marker='o',color='#178052')
    axes[1].set(xlabel='Optimizer step',ylabel='Full-string accuracy',title='Validation only (22 images)',ylim=(0,1))
    for axis in axes:axis.grid(alpha=.2)
    fig.savefig(a.report_dir/'training-curves.png',dpi=160);plt.close(fig)
    esc=html.escape;lines=['<!doctype html><meta charset="utf-8"><title>328张真实验证码微调结果</title>',
      '<style>body{font:17px/1.8 system-ui;max-width:1080px;margin:32px auto;padding:0 22px;color:#17334b}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd6df;padding:10px;text-align:left}th{background:#eaf0f5}img{max-width:100%}.note{background:#fff4d7;padding:16px}</style>',
      '<h1>328张人工审核验证码：本地微调结果</h1>',
      '<p>冻结247张训练、22张验证、59张测试；7张无法辨认未训练。自动建议未作为真值。所有模型、优化器、数据版本和预测均保留。</p>',
      '<p>英文采用已约定的ASCII大写规范；保留原始输出和严格大小写命中。整串命中、指定颜色答案和CER分别统计，掩膜缺失记needs_review，不算空答案命中。</p>',
      '<h2>微调前后比较</h2><table><tr><th>集合与任务</th><th>微调前</th><th>微调后</th><th>字符错误率：前 → 后</th></tr>']
    for split in ['val','test']:
        for task,label in [('full','完整文字'),('target','指定颜色答案（HSV过滤）')]:
            before=report[split]['before'][task];after=report[split]['after'][task]
            lines.append(f'<tr><td>{split} · {label}</td><td>{before["accepted_exact"]}/{before["samples"]} ({before["accuracy"]:.1%})</td><td>{after["accepted_exact"]}/{after["samples"]} ({after["accuracy"]:.1%})</td><td>{before["cer"]:.4f} → {after["cer"]:.4f}</td></tr>')
    lines+=['</table>','<p class="note">验证集仅22张，用于选型；59张测试只在选型完成后做最终比较。测试结果仍属于这一批验证码，不能代表所有网站样式或未来数据。黄色测试仅4张，验证集没有黄色样本。中文字符覆盖有限。</p>',
      '<h2>训练曲线</h2><img src="training-curves.png" alt="training curves">',
      f'<h2>当前瓶颈</h2><p>本轮微调的是完整文字识别器，颜色仍由固定HSV规则过滤，没有训练新的颜色分类头。测试集中含中文整串命中{report["test_groups"]["contains_chinese"]["accepted_exact"]}/{report["test_groups"]["contains_chinese"]["samples"]}；黑色目标答案命中{report["test"]["after"]["target"]["by_color"]["black"]["accepted_exact"]}/{report["test"]["after"]["target"]["by_color"]["black"]["samples"]}。后续需要增加真实中文覆盖，并单独改善颜色处理；不能据整体提升承诺所有颜色或中文均可靠。</p>',
      '<h2>Apple GPU为什么未参与本轮Paddle训练</h2><p>本机M4 10核GPU可用；PyTorch2.15的MPS卷积与CTC前后向已实测通过。Paddle官方Mac版仅CPU，所以这轮仍是CPU实验。PyTorch/Transformers已有相关模型，但整套权重、NRTR辅助头、损失与恢复还未迁移，不能把GPU小测说成整模型GPU微调通过。</p>',
      '<h2>资料与算子核查</h2><p><a href="research-operators.md">官方文档与固定源码研究笔记</a> · <a href="sources.json">30条来源与哈希</a> · <a href="operator-checks.json">CTC穷举与数值梯度、Conv/BN/LayerNorm探针</a> · <a href="mps-backend-probe.json">MPS硬件/算子探针</a></p>',
      '<h2>模型与完整报告</h2><pre>'+esc(json.dumps({k:report[k] for k in ['selected_checkpoint','training','artifacts']},ensure_ascii=False,indent=2))+'</pre>',
      '<h2>测试逐图对比</h2><table><tr><th>ID</th><th>人工真值</th><th>微调前</th><th>微调后</th></tr>']
    before={r['id']:r for r in [json.loads(l) for l in (a.report_dir/'before-test/full-predictions.jsonl').read_text().splitlines()]}
    for line in (a.report_dir/'after-test/full-predictions.jsonl').read_text().splitlines():
        row=json.loads(line);b=before[row['id']]
        lines.append('<tr>'+''.join('<td>'+esc(str(v))+'</td>' for v in [row['id'][:12],row['truth'],b['prediction'],row['prediction']])+'</tr>')
    lines.append('</table>');(a.report_dir/'微调效果报告.html').write_text(''.join(lines))
    print(a.report_dir/'微调效果报告.html')
