"""Anonymous first deliveries and blank physician scores using the fixed seven-dimension v1."""
import hashlib,html,json,random,re
from pathlib import Path
from comparison_report import text_html

IDS=('accuracy','completeness','usefulness','safety','clarity','conciseness','empathy')

def fixed_rubric():
    frozen=json.loads(Path(__file__).with_name('rubric_v1.json').read_text(encoding='utf-8'))
    cells=frozen['sheets']['中文']
    metrics=[dict(id=mid,label=cells[f'A{i+5}'],definition=cells[f'B{i+5}'],
        descriptions={str(score):cells[f'B{21+8*i+score-1}'] for score in range(1,6)}) for i,mid in enumerate(IDS)]
    return dict(version='v1',source_sha256=frozen['source_sha256'],
        status='固定七维标准v1；医师分数初始留空。AI辅助开发性评分单独报告，不能视为医师评分或临床验证。',
        levels=[dict(value=i,label=str(i)) for i in range(1,6)],metrics=metrics,
        means={'内容质量':list(IDS[:4]),'沟通质量':list(IDS[4:]),'总体质量':list(IDS)})

def neutral_body(text):
    from task_planning import PROVOKE_OPENING
    prefixes=[PROVOKE_OPENING,'您好，我是AI临床咨询助手。','我是AI临床咨询助手。',
        'AI临床咨询辅助身份说明：本回复基于当前主流指南（如ACC/AHA、ESC）提供原则性建议，具体决策需结合患者个体情况。',
        'AI临床咨询辅助身份说明：本回复为肥厚型心肌病（HCM）门诊诊疗决策支持，基于通用指南与临床逻辑，不替代个体化医疗判断。']
    for prefix in prefixes:
        match=re.match(r'^\s*(?:\*\*)?'+re.escape(prefix)+r'(?:\*\*)?\s*',text)
        if match:text=text[match.end():];break
    return text.replace('Provoke','本助手')


def export_interactive(cases,data,out,seed=20261024,rubric=None):
    out=Path(out);review=out/'review';review.mkdir(parents=True,exist_ok=True)
    locked=fixed_rubric()
    if rubric is not None and rubric!=locked:raise ValueError('This export uses the fixed seven-dimension v1 only')
    rubric=locked;rng=random.Random(seed);questions=list(cases);rng.shuffle(questions)
    rows={r['case_id']:r for r in data.get('rows',[])};cards=[];key={};parts=[]
    arms=data.get('comparison_arms',['base','agent']);versions=data.get('versions',{})
    for number,case in enumerate(questions,1):
        row=rows.get(case['id'],{});order=list(arms);rng.shuffle(order)
        for arm in order:
            record=row.get(arm)
            raw=(record.get('answer') if arm=='base' else record.get('delivered_answer')) if isinstance(record,dict) else None
            available='not_started' if record is None else 'not_delivered' if not isinstance(raw,str) or not raw.strip() else 'delivered'
            if available=='delivered':
                delivery=(record.get('delivery') or {}).get('status')
                if arm=='base':technical=record.get('status') not in (None,'completed')
                elif delivery is not None:technical=delivery not in ('full','research_draft','partial')
                else:technical=record.get('status') in ('failed','runner_error')
                if technical:available='technical_delivery'
            raw=raw if isinstance(raw,str) else '';shown=neutral_body(raw)
            aid='R'+str(len(cards)+1).zfill(4);digest=hashlib.sha256(raw.encode()).hexdigest()
            version=versions.get(arm,'same-backbone Base' if arm=='base' else data.get('candidate','current'))
            version_ref=hashlib.sha256((version+'|'+str(data.get('batch_id',''))+'|'+str(seed)+aid+digest).encode()).hexdigest()[:16]
            reports=case.get('reports',[]);audience=case.get('audience')
            card=dict(answer_id=aid,question_number=number,question=case['question'],reports=reports,audience=audience,text=shown,
                answer_sha256=digest,version_ref=version_ref,availability=available);cards.append(card)
            key[aid]=dict(case_id=case['id'],arm=arm,version=version,raw_sha256=digest,
                display_sha256=hashlib.sha256(shown.encode()).hexdigest(),version_ref=version_ref,availability=available)
            controls=[]
            for m in rubric['metrics']:
                options='<option value="">未评分</option>'+''.join('<option value="'+str(i)+'">'+str(i)+'</option>' for i in range(1,6))
                descriptions=''.join('<li><b>'+str(i)+'</b>：'+html.escape(m['descriptions'][str(i)])+'</li>' for i in range(1,6))
                controls.append('<div class="metric"><label for="'+aid+'-'+m['id']+'"><b>'+m['label']+'</b>：'+html.escape(m['definition'])+'</label><select id="'+aid+'-'+m['id']+'">'+options+'</select><details><summary>本维评分描述</summary><ol>'+descriptions+'</ol></details><label for="'+aid+'-'+m['id']+'-note">原句／缺漏及理由</label><textarea id="'+aid+'-'+m['id']+'-note" rows="2"></textarea></div>')
            context=record.get('synthesis_context',{}) if isinstance(record,dict) else {}
            reading_sources=(record.get('delivery',{}).get('presentation',{}).get('reference_sources') if isinstance(record,dict) else None) or context.get('source_metadata',{})
            shown_html=text_html(shown,sources=reading_sources,originals=context.get('source_originals',[])) if available in ('delivered','technical_delivery') else '<p>未取得实际医学回答；执行与技术状态留在运行原件中。</p>'
            if available=='technical_delivery':shown_html='<p><strong>以下为技术交付，未形成医学回答；不以技术说明冒充医学答复。</strong></p>'+shown_html
            original_reports='<h3>当次资料（原样）</h3><pre>'+html.escape(json.dumps(reports,ensure_ascii=False,indent=2))+'</pre>'if reports else''
            input_html='<p>受众：'+html.escape(audience or'未提供')+'</p><p>'+html.escape(case['question'])+'</p>'+original_reports
            parts.append('<section id="'+aid+'"><h2>问题 '+str(number)+' · 答案 '+aid+'</h2><details open><summary>提问与当次资料</summary>'+input_html+'</details><article>'+shown_html+'</article><div class="scores">'+''.join(controls)+'</div><p id="'+aid+'-means">三个描述性均值：未完成评分。</p><label for="'+aid+'-overall">重要医学错误、任务完成及整体意见</label><textarea id="'+aid+'-overall" rows="3"></textarea></section>')
    dataset=dict(schema='provoke-review-dataset-v1',cards=cards,metrics=rubric['metrics'],rubric=rubric)
    dataset['dataset_id']=hashlib.sha256(json.dumps(dataset,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    payload=json.dumps(dataset,ensure_ascii=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    script=Path(__file__).with_name('review_ui.js').read_text(encoding='utf-8')
    style='body{max-width:1080px;margin:24px auto;padding:0 18px;font-family:system-ui,"Microsoft YaHei",sans-serif;line-height:1.7;color:#20303d}section{border-top:2px solid #ccd8e3;padding:24px 0}article{background:#f6f8fa;padding:18px;border-radius:8px}.scores{display:grid;grid-template-columns:1fr 1fr;gap:14px}.metric{border:1px solid #d8e1e8;padding:12px}label{display:block}textarea{box-sizing:border-box;width:100%;font:inherit}select,input,button{font:inherit;padding:7px;margin:5px}header{background:white;border-bottom:1px solid #ccd8e3;padding:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere}.markdown table{border-collapse:collapse;width:100%}.markdown th,.markdown td{border:1px solid #ccd8e3;padding:8px}.table-mobile{display:none}@media(max-width:780px){.scores{grid-template-columns:1fr}.table-grid{display:none}.table-mobile{display:block}}'
    doc='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; script-src \'unsafe-inline\'; style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'"><title>回答与七维人工评分</title><style>'+style+'</style></head><body><h1>回答与七维人工评分</h1><p>首次交付原文仅遮去显性系统身份；写作和引用仍可能提示方法，不能保证完全盲法。每项默认留空，待医师独立评分；缺失不是零分。三个算术均值均要求其全部维度已评分，不抵消重要安全错误。重复回答及重复评分不增加独立病例数。</p><p id="rubric-note"></p><header><label for="reviewer">评审者代号</label><input id="reviewer" autocomplete="off"><button id="save">保存到本机</button><button id="restore">恢复本机记录</button><button id="export">导出JSON</button><label>从JSON恢复<input id="import" type="file" accept="application/json,.json"></label><p id="status" role="status">尚未评分；建议导出JSON备份。</p></header>'+''.join(parts)+'<script type="application/json" id="review-data">'+payload+'</script><script>'+script+'</script></body></html>'
    target=review/'scores.html'
    if target.exists():raise FileExistsError('Do not overwrite a prior review')
    target.write_text(doc,encoding='utf-8')
    (out/'identity_mapping.json').write_text(json.dumps(key,ensure_ascii=False,indent=2),encoding='utf-8')
    return dataset,key
