"""Publish small, explicit study milestones to the authorized project on main."""
import subprocess
from datetime import datetime,timezone
from pathlib import Path
from .storage import ROOT,RUN,RESULTS,file_hash,load,save


def git(*args,check=True):
    return subprocess.run(["git","-C",str(ROOT),*map(str,args)],text=True,capture_output=True,check=check)


class Publisher:
    def __init__(self):
        if git("branch","--show-current").stdout.strip()!="main":
            raise ValueError("Study publication is restricted to an existing main checkout")
        remote=git("remote","get-url","origin").stdout.strip().removesuffix(".git")
        if remote not in ("https://github.com/mantzaris/ICASIS2027","git@github.com:mantzaris/ICASIS2027",
                          "ssh://git@github.com/mantzaris/ICASIS2027"):
            raise ValueError("Expected the ICASIS2027 origin")
        self.receipt=RESULTS/"workstation-progress.json"
        self.rows=load(self.receipt) if self.receipt.exists() else {}
        self.last_push=None

    def checkpoint(self,stage,extra_files=(),note=None):
        paths=[Path(path) for path in extra_files if Path(path).is_file()]
        oversized={str(p.relative_to(ROOT)):{"bytes":p.stat().st_size,"sha256":file_hash(p)}
                   for p in paths if p.stat().st_size > 16*2**20 and p.suffix not in (".tex",".pdf")}
        small=[p for p in paths if str(p.relative_to(ROOT)) not in oversized]
        self.rows[stage]={"utc":datetime.now(timezone.utc).isoformat(),"note":note,
                          "small_artifacts":len(small),"retained_large_files":oversized}
        save(self.receipt,self.rows)
        files=[str(p.relative_to(ROOT)) for p in [*small,self.receipt]]
        git("add","--",*files)
        if git("diff","--cached","--quiet","--",*files,check=False).returncode:
            git("commit","--only","-m","Record acoustic fusion milestone: "+stage,"--",*files)
        self.last_push=git("push","-u","origin","main",check=False)
        if self.last_push.returncode:
            print("The local main checkpoint is saved. The remote rejected or could not receive this push.",flush=True)
        else:
            print("Published main at "+git("rev-parse","--short","HEAD").stdout.strip(),flush=True)


def paths_for(stage):
    from .cohort import cohort_files
    if stage=="audit":
        return list((RESULTS/"audit").glob("*"))+list((ROOT/"manuscript/generated").glob("metadata-*.tex"))+[ROOT/"manuscript/generated/traffic-control.tex"]
    if stage=="acquire":
        index=RUN/"acquisition/inventory.json"
        public=RESULTS/"source-inventory.json"
        records=load(index)
        save(public,{"release":"10.5281/zenodo.21409381","records":len(records),
                     "verified":sum(r["status"]=="verified_bytes" for r in records.values()),"inventory_sha256":file_hash(index)})
        return [public]
    if stage=="freeze":
        from .cohort import qc_dir
        dest=RESULTS/"cohort"
        for source in ("hardware.json","day-flags.json"):
            (dest/source).write_bytes((qc_dir()/source).read_bytes())
        return list(dest.glob("*"))
    if stage=="fit":
        _,work=cohort_files()
        dest=RESULTS/"studies"/work.name
        dest.mkdir(parents=True,exist_ok=True)
        save(dest/"validation-lock.json",load(work/"lock.json"))
        return [dest/"validation-lock.json"]
    if stage=="paper":
        _,work=cohort_files()
        study=RESULTS/"studies"/work.name
        return ([RESULTS/"current.json",RESULTS/"paper-build.json",ROOT/"manuscript/main.tex",ROOT/"manuscript/main.pdf"]
                +list(study.glob("*"))+list((ROOT/"manuscript/generated").glob("*"))+
                list((ROOT/"manuscript/figures").glob("*")))
    return []
