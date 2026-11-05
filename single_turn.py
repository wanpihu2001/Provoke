"""Independent single-turn research questions through the registered Provoke workflow."""
import argparse,json
from pathlib import Path
from compare import execute,load_cases,validate_single_turn_cases,batch_exit_code
from run import load_config,output_root
ROOT=Path(__file__).resolve().parent

def prepare(name,config_path,cases,paired=False):
    if not name or Path(name).name!=name or '/' in name or '\\' in name:
        raise ValueError('Run name must be one path component')
    cases=validate_single_turn_cases(cases)
    config=load_config(config_path)
    key=config.get('comparison_model','qwen37');spec=config['models'][key]
    if spec['model']!='qwen3.7-flash-2026-07-15' or spec.get('extra_body',{}).get('enable_thinking') is not False:
        raise ValueError('Research release requires its frozen qwen3.7 nonthinking configuration')
    config.update(consultation_mode='single_turn',comparison_arms=['base','agent'] if paired else ['agent'],arm_order=['base','agent'] if paired else ['agent'])
    folder=output_root(config)/(name+'_inputs');folder.mkdir(parents=True,exist_ok=False)
    cp=folder/'config.json';qp=folder/'cases.json'
    cp.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    qp.write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8')
    return cp,qp

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True);p.add_argument('--config',required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--question-file');group.add_argument('--cases')
    p.add_argument('--paired',action='store_true')
    a=p.parse_args()
    cases=load_cases(a.cases) if a.cases else [dict(id='question',conversation_id='question',patient_id='patient',turn_number=1,audience='doctor',test_kind='natural_consultation',question=Path(a.question_file).read_text(encoding='utf-8-sig'))]
    if any(not c.get('question','').strip() for c in cases):raise ValueError('Nonempty question required')
    config,questions=prepare(a.name,a.config,cases,a.paired)
    target=execute(a.name,config_path=config,cases_path=questions)
    print(target)
    return batch_exit_code(target)

if __name__=='__main__':raise SystemExit(main())
