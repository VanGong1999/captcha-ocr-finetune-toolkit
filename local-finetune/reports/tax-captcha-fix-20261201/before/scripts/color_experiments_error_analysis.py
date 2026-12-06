"""Render original frozen-val mobile failures; never changes labels or reads test images."""
import argparse,json
from pathlib import Path
import cv2
from PIL import Image,ImageDraw,ImageFont
from evaluation_data import read_records
from colors import filter_color

COLOR_RGB={'black':(25,25,25),'blue':(30,65,220),'red':(210,30,40),'yellow':(155,115,0)}
COLOR_ZH={'black':'黑','blue':'蓝','red':'红','yellow':'黄'}
ANALYSIS={
'1160b7134f':dict(primary='OCR',cause='全文中文及相邻E错认；颜色序列与冻结标签一致。',secondary='HSV保留首字“更”，但其余“齐老”仍错；当前整串择一不能补齐真值。',potential='需要提高中文/混合字形识别；仅改颜色规则不能解决。'),
'176a7c74e8':dict(primary='疑似人工颜色标签错误',cause='冻结蓝目标为空，但原图中部有明显蓝色笔画；两路均输出A3C。',secondary='全文另有“坪/毕”“闪/A”错认。冻结颜色把后四字均记为黑，需人工确认。',potential='应先独立核对颜色标签；不能通过算法输出空串来迎合疑似误标。'),
'1953f0e85b':dict(primary='OCR',cause='拥挤中文发生错认和漏字；全文仅输出“低招DY”。',secondary='黑色HSV视图只剩稀疏深色像素，遮罩OCR为空；原图定位的各字均为黑。',potential='需要中文字符/拥挤字形建模；恢复笔画的掩膜可能改善，但尚未证实。'),
'2dcc26fac7':dict(primary='OCR',cause='最终答案仅“示/齐”错认；HSV已去掉完整定位多选的中间字符。',secondary='全文W→M，CTC近邻颜色又把该位置判蓝，形成“齐MZ”；HSV为“齐Z”。',potential='颜色定位副错已被当前融合缓解；最终还需中文识别纠正。'),
}

def main():
 a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=Path('reports/accuracy-goal/color-generic/mps-mobile-v1'));a.add_argument('--out',type=Path,required=True);args=a.parse_args();args.out.mkdir(parents=True,exist_ok=False)
 data=Path('data/real-reviewed-20261201-v1');labels={r['id']:r for r in read_records(data,'reviewed','val')};fail=json.loads((args.root/'val-failures.json').read_text());full={r['id']:r for r in json.loads((args.root/'full.json').read_text()) if r['split']=='val'}
 fontpath='/System/Library/Fonts/Hiragino Sans GB.ttc';font=ImageFont.truetype(fontpath,26);small=ImageFont.truetype(fontpath,21);title=ImageFont.truetype(fontpath,32)
 cards=[];report=[]
 def write(d,xy,text,font=font,fill=(25,30,40)):
  d.text(xy,text,font=font,fill=fill)
 def colors(d,x,y,text,cs):
  for ch,c in zip(text,cs):
   token=ch+':'+COLOR_ZH[c]+'  ';write(d,(x,y),token,fill=COLOR_RGB[c]);x+=d.textlength(token,font=font)
 for number,row in enumerate(fail,1):
  label=labels[row['id']];original=cv2.imread(str(data/label['image']));mask,_=filter_color(original,row['target']);card=Image.new('RGB',(1800,740),'white');d=ImageDraw.Draw(card);reason=ANALYSIS[row['id'][:10]]
  write(d,(22,12),f'{number}. {row["id"][:16]}   目标:{COLOR_ZH[row["target"]]}   归因:{reason["primary"]}',title)
  for im,y,name in [(original,85,'原图 ×6（仅展示缩放，源文件未变）'),(mask,425,'原HSV目标视图 ×6')]:
   write(d,(22,y-30),name,small);rgb=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).resize((720,300),Image.Resampling.NEAREST);card.paste(rgb,(22,y))
  x=775
  for y,text in [(80,'全文冻结: '+label['text']),(123,'全文预测: '+row['full_text']),(166,'冻结逐字颜色：'),(252,'预测逐字颜色：'),(338,'最终冻结答案: '+json.dumps(row['truth'],ensure_ascii=False)),(381,'最终模型答案: '+json.dumps(row['answer'],ensure_ascii=False)),(424,'完整定位答案: '+row['localized_answer']),(467,'HSV答案: '+json.dumps(row['masked_answer'],ensure_ascii=False)),(510,'最终采用: '+row['view'])]:write(d,(x,y),text)
  colors(d,x,207,label['text'],label['colors']);colors(d,x,293,row['full_text'],row['full_colors'])
  # Wrap causes at fixed CJK-friendly width for reproducible, readable output.
  y=563
  for text in [reason['cause'],reason['secondary']]:
   current=''
   for ch in text:
    if d.textlength(current+ch,font=small)>990:write(d,(x,y),current,small);y+=30;current=''
    current+=ch
   if current:write(d,(x,y),current,small);y+=30
  out=args.out/f'{number}-{row["id"][:10]}.png';card.save(out);cards.append(card)
  report.append(dict(id=row['id'],image=label['image'],truth_text=label['text'],truth_colors=label['colors'],prediction_text=row['full_text'],prediction_colors=row['full_colors'],truth_answer=row['truth'],predicted_answer=row['answer'],target=row['target'],**reason))
 contact=Image.new('RGB',(1800,len(cards)*760),(230,234,239))
 for i,card in enumerate(cards):contact.paste(card,(0,i*760))
 contact.save(args.out/'contact-sheet.png')
 summary=dict(failures=4,primary_ocr=3,primary_suspected_label=1,secondary_localization=1,secondary_hsv_degradation=1,observed_remaining_failures_fixable_by_color_only=0,notes=['Primary categories are disjoint; secondary categories overlap','Three OCR failures are algorithmic improvement opportunities, not demonstrated fixes','One suspected label inconsistency needs human review; frozen labels unchanged','No test59 images/predictions/metrics used in any configuration selection'])
 (args.out/'analysis.json').write_text(json.dumps(dict(summary=summary,cases=report),ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
