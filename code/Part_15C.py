# PART 15C | Terminal interruptions only. No refitting or earlier experiments.
from pathlib import Path
import hashlib, io, json, tempfile, zipfile
import numpy as np
import pandas as pd

# Frozen Part 15A fields plus Part 15B evidence and signed margin for the chaser.
# R = report-supported, S = inferred from commentary sequence.
data = """id fmt sex chaser first balls wkts score target margin evidence
1526566 T20 F West_Indies 211 60 3 61 102 -40 R
1528302 T20 M France 207 48 4 67 96 -28 S
1531698 ODI M Nepal 305 221 7 155 258 -102 R
1538455 T20 M Nepal 188 69 2 114 96 19 R
1532480 ODI M Australia 284 254 9 191 278 -86 R
1545676 T20 M Luxembourg 156 84 4 97 104 -6 S
1545677 T20 M Czech_Republic 211 53 5 24 116 -91 R
1552917 T20 M Botswana 183 96 6 146 153 -6 S
1525657 ODI M South_Africa 322 168 4 145 191 -45 R
1554570 T20 M Malaysia 140 60 5 72 80 -7 S
1539438 ODI M India 134 156 7 113 110 4 R
1539521 T20 F Bangladesh 177 114 7 107 172 -64 R"""
d = pd.read_csv(io.StringIO(data), sep=r"\s+", dtype={"id":str})
assert d.id.nunique() == len(d) == 12 and (d.evidence=="R").sum()==8
assert (d.score - d.margin == d.target - 1).all()

base = Path("/kaggle/working")
roots = [base, Path("/kaggle/input")]
name = "public_resource_ODI.npy"
sha = "92acab84d95ea1ea02ae6a56014e9fd928f7dc4be4a16ffabe59e7fba67a3277"
def load_table():
    def valid(b):
        return hashlib.sha256(b).hexdigest() == sha
    for root in roots:
        for p in root.rglob(name):
            if p.is_file() and p.stat().st_size < 1000000:
                b = p.read_bytes()
                if valid(b): return b, str(p)
    for root in roots:
        for p in root.rglob("*.zip"):
            try:
                with zipfile.ZipFile(p) as z:
                    for m in z.infolist():
                        if m.filename.split("/")[-1]==name and m.file_size<1000000:
                            b=z.read(m)
                            if valid(b): return b, str(p)+"!"+m.filename
            except (OSError, RuntimeError, zipfile.BadZipFile):
                continue
    raise FileNotFoundError("Attach the original public_resource_ODI.npy from validation_freeze/v1/public_resources as Kaggle input. Part 15A.zip contains its hash only. No training needed.")
raw, source = load_table()
R = np.rint(1000*np.load(io.BytesIO(raw),allow_pickle=False)).astype(np.int64)
assert R.shape==(301,11) and R[120,0]==566 and R[300,0]==1000

# Conditional on full original allocations and no earlier resource loss.
d["N"] = d.fmt.map({"T20":120,"ODI":300})
d["left"] = d.N-d.balls
assert (d.left>0).all() and d.wkts.between(0,9).all()
d["full"] = R[d.N.to_numpy(),0]
d["remaining"] = R[d.left.to_numpy(),d.wkts.to_numpy()]
d["used"] = d.full-d.remaining
assert d.used.between(0,d.full).all()
d["recorded_par"] = d.target-1
d["public_par"] = d["first"]*d.used//d.full
d["gap"] = d.public_par-d.recorded_par
d["abs_gap"] = d.gap.abs()
d["public_margin"] = d.score-d.public_par
def verdict(m):
    return np.select([m>0,m<0],["chaser","defender"],default="tie")
d["recorded_result"] = verdict(d.margin)
d["public_result"] = verdict(d.public_margin)
d["changed"] = d.public_result!=d.recorded_result
d["opposite_winner"] = d.margin*d.public_margin<0
assert (d.public_margin == d.margin-d.gap).all()

primary = d[d.evidence=="R"]
def stats(label,x):
    return dict(group=label,n=len(x),mean_gap=x.gap.mean(),MAE=x.abs_gap.mean(),
                median_abs=x.abs_gap.median(),max_abs=x.abs_gap.max(),
                below=(x.gap<0).sum(),exact=(x.gap==0).sum(),above=(x.gap>0).sum(),
                changed=x.changed.sum(),opposite=x.opposite_winner.sum(),
                public_ties=(x.public_margin==0).sum())
groups = {"report_8":primary, "all_12":d, "sequence_4":d[d.evidence=="S"],
          "report_without_2_flagged":primary[~primary.id.isin(["1525657","1539521"])]}
for fmt in ["ODI","T20"]:
    groups["report_"+fmt]=primary[primary.fmt==fmt]
summary = pd.DataFrame([stats(k,v) for k,v in groups.items()])
loo = pd.DataFrame([stats("omit_"+i,primary[primary.id!=i]) for i in primary.id])
print("Verified resource file",source)
print(d[["id","fmt","chaser","evidence","score","recorded_par","public_par",
         "gap","margin","public_margin","changed"]].to_string(index=False))
print(summary.round(3).to_string(index=False))
print("Report-only leave-one-out ranges")
print(loo[["mean_gap","MAE","changed"]].agg(["min","max"]).round(3))
out=Path(tempfile.mkdtemp(prefix="Part15C_",dir=base))
for filename,x in [("matches",d),("summary",summary),("leave_one_out",loo)]:
    x.to_csv(out/(filename+".csv"),index=False)
(out/"manifest.json").write_text(json.dumps(dict(
    source=source,resource_sha256=sha,inputs=data,
    original_15A_zip_sha256="845f26a9e411d6891e512457865b14bee75dd8f8bda6cc3659b421dfde985268",
    assumption="Full original allocations, no previous resource loss. R report-supported, S inferred.",
    flagged={"1525657":"Conflicting margin reports","1539521":"Ambiguous target wording"},
    interpretation="Gap = public minus recorded par. Descriptive reconstruction only."
),indent=2))
archive=out.with_suffix(".zip")
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
    for p in out.iterdir(): z.write(p,p.name)
print(archive)
from IPython.display import FileLink, display
display(FileLink(str(archive)))
