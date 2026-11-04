"""Export first deliveries and blank seven-dimension physician scores; never score medicine."""
import argparse,json
from pathlib import Path
from human_review import export_interactive
from run import output_root

def export_review(cases,data,out,seed=20261024):
    return export_interactive(cases,data,output_root(dict(output_dir=str(Path(out).resolve()))),seed)[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=20261024);a=p.parse_args()
    run=Path(a.run);manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8'));data=json.loads((run/'results.json').read_text(encoding='utf-8'))
    presentation=dict(data,comparison_arms=manifest['comparison_arms'],candidate=manifest['config'].get('candidate','fixed-release'))
    export_review(manifest['cases'],presentation,Path(a.output),a.seed)
if __name__=='__main__':main()
