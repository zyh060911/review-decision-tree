"""零第三方依赖：复现课堂决策树，输出可审计指标与 HTML 结果页。"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import platform
from decision_tree import fit_tree, tree_predict

ROOT = Path(__file__).resolve().parent
LABEL = {'pos': '正面', 'neg': '负面'}

def evaluate(tree, rows):
    actual = [r['label'] for r in rows]
    predicted = [tree_predict(tree, Counter(r['words']))[0] for r in rows]
    # 行为真实标签，列为预测标签，顺序均为 neg / pos。
    cm = [[sum(a == x and p == y for a, p in zip(actual, predicted))
           for y in ('neg', 'pos')] for x in ('neg', 'pos')]
    f1 = []
    for i in (0, 1):
        tp = cm[i][i]
        den = 2 * tp + cm[1-i][i] + cm[i][1-i]
        f1.append(2 * tp / den if den else 0.0)
    return {'accuracy': sum(a == p for a, p in zip(actual, predicted))/len(rows),
            'macro_f1': sum(f1)/2, 'confusion_matrix': cm, 'predictions': predicted}

def trace(tree, text):
    prediction, path = tree_predict(tree, Counter(text.split()))
    return prediction, ' → '.join(('有' if branch == 'yes' else '无') + '「'+word+'」' for word, branch in path)

def rules(tree, prefix=''):
    if 'word' not in tree:
        return [prefix + '判为' + LABEL[tree['label']] + f"（{tree['count']} 条训练样本）"]
    return rules(tree['yes'], prefix + '有「'+tree['word']+'」 → ') + rules(tree['no'], prefix + '无「'+tree['word']+'」 → ')

def run():
    raw = (ROOT/'data/reviews.json').read_bytes()
    data = json.loads(raw)
    train = [r for r in data if r['split']=='train']
    test = [r for r in data if r['split']=='test']
    features = sorted({w for r in train for w in r['words']})
    rows = [(Counter(r['words']),r['label']) for r in train]
    models = {d: fit_tree(rows, features, d) for d in range(1,7)}
    results = [{'depth':d, 'train':evaluate(t,train), 'test':evaluate(t,test)} for d,t in models.items()]
    # 主模型深度 3 沿用课堂预设；深度扫描为描述性对照，不声称独立调参评估。
    main = models[3]
    probes = [('配乐 动听 情节 拖沓','neg'), ('配乐 动听 情节','pos'),
              ('配乐 刺耳 表演 生硬','neg'), ('情节 老套 不 推荐','neg'),
              ('情节 不 拖沓','pos'), ('剧情 糟糕 失望','neg')]
    cases=[]
    for text,expected in probes:
        prediction,path=trace(main,text)
        cases.append({'text':text,'expected':expected,'prediction':prediction,'path':path,
                      'unknown_words':sorted(set(text.split())-set(features)),
                      'correct':prediction==expected})
    result={'generated_at_utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),
            'data_sha256':hashlib.sha256(raw).hexdigest(),'train_size':len(train),'test_size':len(test),
            'vocabulary_size':len(features),'depth_comparison':results,'model_depth':3,
            'model':main,'rules':rules(main),'diagnostic_cases':cases,
            'diagnostic_note':'人工构造的错误分析案例，其中部分取自训练集；不作为独立测试集估计。',
            'baseline_accuracy':0.5}
    out=ROOT/'results';out.mkdir(exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'depth_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['depth','train_accuracy','test_accuracy','test_macro_f1'])
        for r in results: writer.writerow([r['depth'],r['train']['accuracy'],r['test']['accuracy'],r['test']['macro_f1']])
    with (out/'test_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['words','actual','predicted','path'])
        for r in test:
            p,path=trace(main,' '.join(r['words']));writer.writerow([' '.join(r['words']),r['label'],p,path])
    def table(headers, data):
        return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in data)+'</tbody></table>'
    comparisons=table(['最大深度','训练准确率','留出准确率','留出 Macro-F1'],[[r['depth'],f"{r['train']['accuracy']:.2%}",f"{r['test']['accuracy']:.2%}",f"{r['test']['macro_f1']:.4f}"] for r in results])
    case_table=table(['输入影评','人工预期','模型预测','判断路径'],[[c['text'],LABEL[c['expected']],LABEL[c['prediction']],c['path']] for c in cases])
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>影评决策树实验结果</title><style>
body{font-family:"Microsoft YaHei",sans-serif;background:#f4f6f8;color:#172b3a;margin:0;padding:30px}main{max-width:1120px;margin:auto}h1{margin:8px 0 12px;font-size:30px}h2{font-size:21px;margin:26px 0 12px}.meta{color:#536875;font-size:14px}.cards{display:flex;gap:16px;margin:20px 0}.card{background:white;border:1px solid #dce3e8;border-radius:10px;padding:18px;flex:1}.value{font-size:30px;font-weight:bold;color:#126b63}table{width:100%;border-collapse:collapse;background:white;font-size:14px}th{background:#173e50;color:white}td,th{text-align:left;padding:11px;border-bottom:1px solid #dce3e8}tr:nth-child(even){background:#edf4f5}.note{padding:14px;background:#fff4d8;line-height:1.7}li{margin:8px 0}code{font-family:Consolas,monospace}</style><main>
<div class="meta">机器学习实验 · Python 标准库实现 · 由 experiment.py 实际计算生成</div><h1>影评情感分类：决策树深度与错误分析</h1>
<div class="cards"><div class="card">训练 / 留出样本<div class="value">18 / 6</div></div><div class="card">深度 3 留出准确率<div class="value">'''+f"{results[2]['test']['accuracy']:.0%}"+'''</div></div><div class="card">深度 3 训练准确率<div class="value">'''+f"{results[2]['train']['accuracy']:.2%}"+'''</div></div></div>
<p class="note">6 条教学留出样本全部正确，不代表真实影评准确率为 100%。主模型深度 3 来自课程默认设置；下面的扫描属于描述性比较。</p>
<h2>01　树深度对比</h2>'''+comparisons+'''<h2>02　深度 3 的完整分类规则</h2><ul>'''+''.join('<li>'+html.escape(x)+'</li>' for x in rules(main))+'''</ul><h2>03　人工诊断案例</h2>'''+case_table+'''<p class="note">诊断案例不用于调参，也不是随机抽样测试集。词袋特征不能表示否定词与被否定词的关系；未知词不进入词表。</p><p class="meta">运行命令：python experiment.py　｜　详细指标：results/metrics.json</p></main></html>'''
    (out/'dashboard.html').write_text(doc,encoding='utf-8')
    lines=['Decision tree experiment','train=18 test=6',f'vocabulary={len(features)}','depth train_acc test_acc macro_f1']
    for r in results: lines.append(f"{r['depth']:>5} {r['train']['accuracy']:.6f} {r['test']['accuracy']:.6f} {r['test']['macro_f1']:.6f}")
    log='\n'.join(lines)+'\n'
    (out/'run.log').write_text(log,encoding='utf-8');print(log)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text',help='空格分词的影评')
    args=parser.parse_args();r=run()
    if args.text:
        p,path=trace(r['model'],args.text);print(json.dumps({'prediction':p,'path':path},ensure_ascii=False))
