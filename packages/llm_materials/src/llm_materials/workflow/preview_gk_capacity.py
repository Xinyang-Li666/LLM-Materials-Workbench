"""Offline capacity illustration only. No project writes or execution authority."""
import argparse
import json
from pathlib import Path
from .historical_gk import selected


def estimate(rows, occupied, project_limit, trial_limit, remaining_tasks):
    if any(type(x) is not int or x<0 for x in (occupied,project_limit,trial_limit,remaining_tasks)):
        raise ValueError("invalid counts")
    if len(rows)!=19 or len({x["task"] for x in rows})!=19:
        raise ValueError("expected the 19 unique historical parents")
    free=max(0,min(project_limit,trial_limit,15)-occupied)
    budget_ok=remaining_tasks>=len(rows)
    live=min(free,len(rows)) if budget_ok else 0
    groups=[]
    for start,end in ((0,10),(10,13),(13,19)):
        groups.append(dict(materials=[x["material"] for x in rows[start:end]],
                           initial=min(end-start,max(0,live-start))))
    return dict(mode="estimate_only",approved=False,submitted=0,
                capacity=free,remaining_budget_sufficient=budget_ok,
                initial=live,waiting=len(rows)-live,groups=groups)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    for name in ("occupied","project-limit","trial-limit","remaining-tasks"):
        p.add_argument("--"+name,type=int,required=True)
    args=p.parse_args()
    rows=selected(args.root,1)+selected(args.root,2)
    print(json.dumps(estimate(rows,args.occupied,args.project_limit,args.trial_limit,
                              args.remaining_tasks),ensure_ascii=False,indent=2))
