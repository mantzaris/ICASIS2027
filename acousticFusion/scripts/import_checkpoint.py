"""Fast-forward an existing main checkout from a local checkpoint, preserving preexisting files."""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path


def git(directory,*args,check=True):
    return subprocess.run(["git","-C",str(directory),*map(str,args)],check=check,capture_output=True)


def import_into(repo,source):
    repo=repo.resolve()
    if Path(git(repo,"rev-parse","--show-toplevel").stdout.decode().strip())!=repo:
        raise ValueError("Use the ICASIS2027 repository root")
    if git(repo,"symbolic-ref","--short","HEAD").stdout.strip()!=b"main":
        raise ValueError("Destination must already be on main")
    remote=git(repo,"remote","get-url","origin").stdout.decode().strip().removesuffix(".git")
    if remote not in ("https://github.com/mantzaris/ICASIS2027","git@github.com:mantzaris/ICASIS2027",
                      "ssh://git@github.com/mantzaris/ICASIS2027"):
        raise ValueError("Unexpected origin")
    old=git(repo,"rev-parse","--verify","HEAD",check=False)
    base=old.stdout.strip().decode() if old.returncode==0 else None
    if git(repo,"diff","--cached","--quiet",check=False).returncode:
        raise ValueError("Destination has staged changes; preserve them in a local commit first")
    git(repo,"fetch","--no-tags",source.resolve(),"main")
    incoming=git(repo,"rev-parse","FETCH_HEAD").stdout.decode().strip()
    if base==incoming:
        print("main already contains the checkpoint");return
    if base and git(repo,"merge-base","--is-ancestor",base,incoming,check=False).returncode:
        raise ValueError("The two main histories diverge. Nothing in the working tree was changed.")
    records=git(repo,"ls-tree","-r","-z",incoming).stdout.split(b"\0")
    newfiles={}
    for record in filter(None,records):
        meta,raw=record.split(b"\t",1); mode,kind,oid=meta.decode().split()
        rel=Path(os.fsdecode(raw))
        if kind!="blob" or mode not in ("100644","100755") or rel.parts[0]!="acousticFusion" or ".." in rel.parts:
            raise ValueError(f"Unexpected incoming path: {rel}")
        newfiles[rel]=(oid,mode)
    if base:
        before=set(map(os.fsdecode,filter(None,git(repo,"ls-tree","-r","--name-only","-z",base).stdout.split(b"\0"))))
        if before-set(map(str,newfiles)):
            raise ValueError("The update would remove an existing tracked path")
    missing=[]
    for rel,(oid,mode) in newfiles.items():
        dest=repo/rel
        if dest.resolve()!=dest or any(parent.exists() and not parent.is_dir() for parent in dest.parents):
            raise ValueError(f"Path conflict: {dest}")
        if dest.exists():
            if not dest.is_file() or git(repo,"hash-object","--",dest).stdout.decode().strip()!=oid:
                raise ValueError(f"Existing file differs; left intact: {dest}")
        else:
            missing.append((dest,oid,mode))
    for dest,oid,mode in missing:
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as temp:
            path=Path(temp.name)
            try:
                temp.write(git(repo,"cat-file","blob",oid).stdout)
                temp.flush();os.fsync(temp.fileno())
                os.chmod(path,0o755 if mode=="100755" else 0o644)
                os.link(path,dest)  # Never overwrites a file created after preflight.
            finally:
                path.unlink(missing_ok=True)
    current=git(repo,"rev-parse","--verify","HEAD",check=False)
    if (current.stdout.strip() if current.returncode==0 else None)!=(base.encode() if base else None):
        raise ValueError("main changed during import; working copies have been preserved")
    git(repo,"reset","--mixed","--quiet",incoming)
    print(f"Imported {len(missing)} missing files on main at {incoming}. Existing files were preserved.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path.home()/"Documents/repos/ICASIS2027")
    parser.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[2],
                        help="Checkpoint Git repository or main-only bundle")
    args=parser.parse_args()
    import_into(args.repo,args.source)
