"""Locked-reference explanation only: cached evidence + images, no inference/search."""
import argparse,json
from collections import Counter
from pathlib import Path
import cv2
from PIL import Image,ImageDraw,ImageFont
from colors import filter_color

ZH={'black':'黑','red':'红','blue':'蓝','yellow':'黄'}
RGB={'black':(20,20,20),'red':(205,25,35),'blue':(35,60,210),'yellow':(150,105,0)}

def main():
 a=argparse.ArgumentParser();a.add_argument('--source',type=Path,default=Path('reports/accuracy-goal/historical-reference-locked-v1/lr3e5-fullbest'));a.add_argument('--data',type=Path,default=Path('data/real-reviewed-20261201-v1'));a.add_argument('--out',type=Path,required=True);a.add_argument('--annotations',type=Path);args=a.parse_args();args.out.mkdir(parents=True,exist_ok=False)
 rows=[json.loads(l) for l in (args.source/'evidence-predictions.jsonl').read_text().splitlines()];fail=[r for r in rows if not(r['answer'] and r['answer']==r['truth'] and r['status']!='needs_review')];assert len(rows)==59 and len(fail)==16
 fontpath='/System/Library/Fonts/Hiragino Sans GB.ttc';font=ImageFont.truetype(fontpath,26);small=ImageFont.truetype(fontpath,23);title=ImageFont.truetype(fontpath,30)
 cards=[]
 annotations={r['id']:r for r in json.loads(args.annotations.read_text())} if args.annotations else {}
 def text(d,x,y,t,f=font,fill=(20,25,30)):d.text((x,y),t,font=f,fill=fill)
 def colorline(d,x,y,label,t,cs):
  text(d,x,y,label,small);x+=115
  for ch,col in zip(t,cs):
   token=ch+':'+ZH[col]+' ';text(d,x,y,token,fill=RGB[col]);x+=d.textlength(token,font=font)
 for i,r in enumerate(fail,1):
  image=cv2.imread(str(args.data/r['image']));mask,_=filter_color(image,r['target_color']);card=Image.new('RGB',(1100,700),'white');d=ImageDraw.Draw(card)
  text(d,20,10,f'{i:02}. {r["id"][:12]}  目标:{ZH[r["target_color"]]}  {r["status"]}',title)
  for x,im,label in [(20,image,'原图 ×4'),(575,mask,'原HSV目标图 ×4')]:
   text(d,x,53,label,small);card.paste(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).resize((480,200),Image.Resampling.NEAREST),(x,82))
  text(d,20,298,'全文truth: '+r['full_truth']);text(d,575,298,'全文pred: '+r['full_text'])
  colorline(d,20,338,'原逐字色:',r['full_truth'],r['true_colors']);colorline(d,20,380,'预测字色:',r['full_text'],r['full_colors'])
  text(d,20,425,'答案truth: '+json.dumps(r['truth'],ensure_ascii=False)+'    pred: '+json.dumps(r['answer'],ensure_ascii=False))
  text(d,20,467,'视图: '+r['selected_view']+' | 定位: '+json.dumps(r['evidence']['localized_answer'],ensure_ascii=False)+' | HSV: '+json.dumps(r['evidence']['masked']['text'],ensure_ascii=False),small)
  if r['id'] in annotations:
   note=annotations[r['id']];y=510
   for label,content in [('主因['+note['primary_category']+']：',note['primary_detail']),('副因/旁证：',note['secondary_detail']),('不确定：',note['uncertainty'])]:
    current=label
    for ch in content:
     if d.textlength(current+ch,font=small)>1050:text(d,20,y,current,small);y+=28;current=''
     current+=ch
    if current:text(d,20,y,current,small);y+=28
   if y>681:raise ValueError('Explanation overflows card: '+r['id'])
  else:
   text(d,20,512,'主因：待逐图归类',small)
   text(d,20,553,'仅解释锁定后的已见历史参考错误，不用于调参/改标签。',small)
  name=f'case-{i:02}-{r["id"][:10]}.png';card.save(args.out/name);cards.append(card)
  r['case_number']=i;r['card']=name
 for page in range(4):
  canvas=Image.new('RGB',(2240,1440),(225,230,236))
  for j,card in enumerate(cards[page*4:page*4+4]):canvas.paste(card,(10+(j%2)*1120,10+(j//2)*720))
  canvas.save(args.out/f'contact-page-{page+1:02}.png')
 (args.out/'failures-evidence.json').write_text(json.dumps(fail,ensure_ascii=False,indent=2));print('Rendered 16 cards and four pages, no model inference')
if __name__=='__main__':main()
