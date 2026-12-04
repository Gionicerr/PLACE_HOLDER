"""Verify the saved common evaluation and regenerate summary tables and figures; no GPU required."""
import argparse,csv,hashlib,statistics,json
from pathlib import Path
from protocol import ROOT, DATA, CONFIG, read_json, read_jsonl, read_split, score, save_json
from evaluate import adapter_metadata, summarize
from run_c123 import check,sha
LABELS=['baseline','A42','A123','B42','B123','C42','C123']

def verify_predictions(path):
    ref=read_split(DATA,'test','full'); rows=read_jsonl(path)
    if [x['prompt_id'] for x in rows]!=[x['id'] for x in ref]: raise ValueError(f'Wrong test IDs: {path}')
    for x,r in zip(rows,ref,strict=True):
        a,c=score(x['response'],r['reference_answer'])
        if x['reference_answer']!=r['reference_answer'] or x['extracted_answer']!=a or x['is_correct']!=c:
            raise ValueError(f'Score mismatch in {path}: {x["prompt_id"]}')
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--evaluation',type=Path,default=ROOT/'results/common_eval'); parser.add_argument('--out',type=Path,default=ROOT/'report/generated'); args=parser.parse_args()
    check('full'); out=args.out; out.mkdir(parents=True,exist_ok=True)
    teacher=[read_json(ROOT/f'data/teachers/full/teacher_{t}.metrics.json') for t in 'ABC']
    ev=read_json(args.evaluation/'metrics.json'); p=ev['protocol']
    assert p['source_split_sha256']==CONFIG['data']['test']['sha256'] and p['split']=='test' and p['stage']=='full' and p['revision']==read_json(ROOT/'configs/C123.json')['revision'] and p['decoding']=='greedy' and p['max_new_tokens']==192 and p['dtype']=='float32' and p['batch_size']==8
    assert set(ev['models'])==set(LABELS), 'expected baseline + six adapters'
    for label,m in ev['models'].items():
        rows=verify_predictions(args.evaluation/f'{label}.predictions.jsonl'); expected=summarize(rows)
        assert all(m[k]==v for k,v in expected.items()),f'metrics mismatch {label}'
        if label!='baseline':
            adapter=ROOT/'results'/label/'adapter'
            if label=='A123' and not adapter.is_dir(): adapter=ROOT/'results/A123/full/training/adapter'
            if adapter.is_dir():
                assert adapter_metadata(adapter)['adapter_sha256']==m['adapter_sha256'], f'adapter mismatch {label}'
            else: print(f'{label}: adapter not present locally; saved prediction metrics verified, adapter hash not rechecked')
    measured=ev['models']; source={k:'common evaluation (rescored)' for k in LABELS}
    records=[]
    for label in LABELS:
        m=measured.get(label,{}); d=ROOT/f'results/{label}' if label=='C123' else ROOT/f'results/member06_metadata/{label}'; r=read_json(d/'run_results.json') if (d/'run_results.json').exists() else {}; config=read_json(d/'run_config.json') if (d/'run_config.json').exists() else {}
        peak=r.get('peak_cuda_memory_allocated_bytes'); rec={'run':label,'teacher':label[0] if label!='baseline' else None,'seed':config.get('seed'),'n':m.get('n'),'correct':m.get('correct'),'accuracy':m.get('accuracy'),'invalid_format_rate':m.get('invalid_format_rate'),'delta_pp':round(100*(m['accuracy']-measured['baseline']['accuracy']),8) if 'accuracy' in m else None,'train_seconds':r.get('train_time_seconds'),'peak_vram_gib':round(peak/2**30,3) if peak is not None else None,'train_loss':r.get('train_loss'),'validation_loss':r.get('eval_loss'),'adapter_sha256':m.get('adapter_sha256'),'source':source.get(label,'not evaluated')}; records.append(rec)
    def write_csv(path,rows):
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_csv(out/'student_metrics.csv',records)
    teacher_rows=[dict(teacher=t['teacher_id'],n=t['n'],correct=t['correct'],accuracy=t['accuracy'],invalid_format_rate=t['invalid_format_rate'],mean_tokens=t['response_tokens']['mean'],generation_seconds=t['summed_generation_seconds']) for t in teacher]
    write_csv(out/'teacher_metrics.csv',teacher_rows)
    groups=[]
    for t in 'ABC':
        vals=[r['accuracy'] for r in records if r['teacher']==t and r['accuracy'] is not None]; groups.append(dict(teacher=t,n=len(vals),mean=statistics.mean(vals) if vals else None,sd=statistics.stdev(vals) if len(vals)>1 else None,minimum=min(vals) if vals else None,maximum=max(vals) if vals else None))
    write_csv(out/'teacher_groups.csv',groups); save_json(out/'summary.json',{'complete':bool(args.evaluation),'teachers':teacher_rows,'students':records,'groups':groups})
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def bars(name,labels,values,ylabel):
        fig,ax=plt.subplots(figsize=(8,4)); valid=[(i,v) for i,v in enumerate(values) if v is not None]; ax.bar([i for i,v in valid],[v for i,v in valid],color='#426b92'); ax.set_xticks(range(len(labels)),labels,rotation=20); ax.set_ylabel(ylabel); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
        for i,v in valid: ax.annotate(f'{v:.1f}',(i,v),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
        for i,v in enumerate(values):
            if v is None: ax.text(i,.02,'N/A',transform=ax.get_xaxis_transform(),ha='center',fontsize=8)
        ax.margins(y=.15); fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=160); plt.close(fig)
    bars('teacher_accuracy',[r['teacher'] for r in teacher_rows],[100*r['accuracy'] for r in teacher_rows],'Accuracy (%)')
    bars('student_accuracy',LABELS,[None if r['accuracy'] is None else 100*r['accuracy'] for r in records],'Accuracy (%)')
    bars('training_time',LABELS[1:],[r['train_seconds'] for r in records[1:]],'Training time (s)')
    bars('peak_vram',LABELS[1:],[r['peak_vram_gib'] for r in records[1:]],'Peak allocated VRAM (GiB)')
    fig,ax=plt.subplots(figsize=(6,4)); tx={r['teacher']:100*r['accuracy'] for r in teacher_rows}
    for r in records[1:]:
        if r['accuracy'] is not None: ax.scatter(tx[r['teacher']],100*r['accuracy']); ax.annotate(r['run'],(tx[r['teacher']],100*r['accuracy']),xytext=(4,4),textcoords='offset points')
    ax.set(xlabel='Teacher accuracy (%)',ylabel='Student accuracy (%)'); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/'teacher_student.png',dpi=160); plt.close(fig)
    def fmt(x,scale=1): return '—' if x is None else f'{x*scale:.1f}'.replace('.',',')
    lines=['# Результаты исследования','',('Единая повторная оценка всех шести адаптеров.' if args.evaluation else 'Промежуточная сводка: часть метрик взята из архивов, общая оценка ещё не выполнена.'),'','| Запуск | Верно / 200 | Accuracy, % | Invalid, % | Δ, п. п. | Время, с | VRAM, GiB |','|---|---:|---:|---:|---:|---:|---:|']
    for r in records: lines.append(f"| {r['run']} | {r['correct'] if r['correct'] is not None else '—'} | {fmt(r['accuracy'],100)} | {fmt(r['invalid_format_rate'],100)} | {fmt(r['delta_pp'])} | {fmt(r['train_seconds'])} | {fmt(r['peak_vram_gib'])} |")
    lines+=['','## Группы Teacher','', '| Teacher | Число измеренных запусков | Среднее, % | SD, п. п. |','|---|---:|---:|---:|']
    for g in groups: lines.append(f"| {g['teacher']} | {g['n']} | {fmt(g['mean'],100)} | {fmt(g['sd'],100)} |")
    lines+=['','Teacher B показала 62,4%, C — 56,8%, A — 35,8%. Размер Teacher не гарантирует лучшей точности при фиксированном формате и ограничении 192 токена.','', 'B42 — исходный адаптер от 18 ноября, а не повтор от 22 ноября; дополнительные результаты verifiedMix (72/200) исключены из основной матрицы, поскольку изменены состав и фильтрация данных.','', 'Строгая метрика смешивает математическую корректность и соблюдение формата. Два seed не позволяют сделать сильный статистический вывод. GPU различаются; время обучения нельзя трактовать только как эффект Teacher.']
    if args.evaluation:
        ranked=sorted(groups,key=lambda g:g['mean'],reverse=True); lines+=['',f"На двух seed наибольшую среднюю accuracy Student дала Teacher {ranked[0]['teacher']} ({fmt(ranked[0]['mean'],100)}%).", 'Порядок групп Student '+('совпадает' if [g['teacher'] for g in ranked]==['B','C','A'] else 'не полностью совпадает')+' с порядком точности Teacher (B, C, A).']
    else: lines+=['','Окончательная проверка гипотезы отложена до получения C123 и единой оценки.']
    (out/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('Saved',out,flush=True)
if __name__=='__main__':main()
