#!/usr/bin/env python3
"""Execute minimum-size robustness and object-level resampling analyses."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist
from .datasets.dicom import read_segmentation_from_zip,reconstruct_instances
from .morphometry import equivalent_diameter_mm

SEED=20261120; REPS=5000
THRESH=[0,.5,1,1.5,2,3]; SIX=ndi.generate_binary_structure(3,1); FULL=ndi.generate_binary_structure(3,3)

from .resampling import rt


def cat(d): return 0 if d<2 else 1 if d<5 else 2 if d<10 else 3
def group_metrics(l6,l26,spacing):
 n6=int(l6.max()); n26=int(l26.max()); vv=float(np.prod(spacing)); mergers=cross=participating=maxmult=0
 active=l6>0; pairs=np.unique(np.stack([l6[active],l26[active]],axis=1),axis=0)
 size6=np.bincount(l6.ravel(),minlength=n6+1); size26=np.bincount(l26.ravel(),minlength=n26+1)
 order=np.argsort(pairs[:,1]); pairs=pairs[order]; gids,starts,counts=np.unique(pairs[:,1],return_index=True,return_counts=True)
 for gid,start,m in zip(gids,starts,counts):
  ids=pairs[start:start+m,0]; maxmult=max(maxmult,int(m))
  if m>1:
   mergers+=1; participating+=int(m); gd=equivalent_diameter_mm(float(size26[gid]*vv))
   cross+=int(any(cat(gd)>cat(equivalent_diameter_mm(float(size6[i]*vv))) for i in ids))
 return n6,n26,mergers,participating,cross,maxmult

def wp1(archive, manifest_path, output):
 rows=[]; manifest=pd.read_csv(manifest_path)
 for k,r in manifest.iterrows():
  sem,spacing,_=read_segmentation_from_zip(archive,r.segmentation_zip_member); l6,n6=reconstruct_instances(sem,connectivity=1); mask=l6>0; vv=float(np.prod(spacing)); vol0=mask.sum()*vv
  l26,n26=reconstruct_instances(sem,connectivity=3)
  s6=np.bincount(l6.ravel(),minlength=n6+1); s26=np.bincount(l26.ravel(),minlength=n26+1)
  d6=np.asarray([equivalent_diameter_mm(float(v*vv)) for v in s6[1:]]); d26=np.asarray([equivalent_diameter_mm(float(v*vv)) for v in s26[1:]])
  for t in THRESH:
   keep6=np.where(d6>=t)[0]+1; keep26=np.where(d26>=t)[0]+1
   # Protocol A: independently filtered partitions; correspondence is intentionally not forced.
   c6=len(keep6); c26=len(keep26); va=s6[keep6].sum()*vv if len(keep6) else 0; vb=s26[keep26].sum()*vv if len(keep26) else 0
   rows.append(dict(protocol="A_independent_post_reconstruction",threshold_mm=t,acquisition_id=r.acquisition_id,participant_id=r.participant_id,
      count_6=c6,count_26=c26,absolute_count_difference=abs(c6-c26),relative_count_difference=(c6-c26)/max(c6,1),affected=int(c6!=c26),
      merger_groups=np.nan,source_components_in_mergers=np.nan,category_crossing_groups=np.nan,max_merger_multiplicity=np.nan,
      retained_volume_6_fraction=va/max(vol0,1e-12),retained_volume_26_fraction=vb/max(vol0,1e-12),common_retained_volume_fraction=np.nan,removed_volume_mm3=np.nan))
   # Protocol B: remove sub-threshold 6-components once, then reconstruct both arms on identical foreground.
   common=np.isin(l6,keep6); b6,bc6=ndi.label(common,structure=SIX); b26,bc26=ndi.label(common,structure=FULL)
   x6,x26,mg,part,cross,mmax=group_metrics(b6,b26,spacing)
   retained=common.sum()*vv
   rows.append(dict(protocol="B_common_6_reference_mask",threshold_mm=t,acquisition_id=r.acquisition_id,participant_id=r.participant_id,
      count_6=x6,count_26=x26,absolute_count_difference=abs(x6-x26),relative_count_difference=(x6-x26)/max(x6,1),affected=int(x6!=x26),
      merger_groups=mg,source_components_in_mergers=part,category_crossing_groups=cross,max_merger_multiplicity=mmax,
      retained_volume_6_fraction=np.nan,retained_volume_26_fraction=np.nan,common_retained_volume_fraction=retained/max(vol0,1e-12),removed_volume_mm3=vol0-retained))
  if (k+1)%50==0: print(f"wp1 {k+1}/{len(manifest)}",flush=True)
 df=pd.DataFrame(rows); df.to_csv(output/"per_acquisition_size_sensitivity.csv",index=False)
 summary=[]
 for (p,t),g in df.groupby(["protocol","threshold_mm"]):
  pg=g.groupby("participant_id").agg(affected=("affected","mean"),absdiff=("absolute_count_difference","mean"),reldiff=("relative_count_difference","mean"))
  summary.append(dict(protocol=p,threshold_mm=t,n_acquisitions=len(g),affected_acquisitions=int(g.affected.sum()),affected_fraction=g.affected.mean(),
   mean_absolute_count_difference=g.absolute_count_difference.mean(),median_absolute_count_difference=g.absolute_count_difference.median(),
   acquisition_weighted_relative_difference=g.relative_count_difference.mean(),participant_weighted_affected_fraction=pg.affected.mean(),
   participant_weighted_relative_difference=pg.reldiff.mean(),merger_groups=g.merger_groups.sum(min_count=1),source_components_in_mergers=g.source_components_in_mergers.sum(min_count=1),
   category_crossing_groups=g.category_crossing_groups.sum(min_count=1),mean_common_volume_retained=g.common_retained_volume_fraction.mean(),
   mean_6_volume_retained=g.retained_volume_6_fraction.mean(),mean_26_volume_retained=g.retained_volume_26_fraction.mean()))
 s=pd.DataFrame(summary); s.to_csv(output/"size_sensitivity_summary.csv",index=False)
 return df,s

def wp1_graph(components, diagonal_contacts, manifest_path, output):
 """Exact whole-component filtering using verified 6-component contact graphs."""
 comp=pd.read_csv(components)
 contacts=pd.read_csv(diagonal_contacts)
 manifest=pd.read_csv(manifest_path)[["acquisition_id","participant_id"]]
 rows=[]
 by_contacts={a:g for a,g in contacts.groupby("acquisition_id")}
 by_comp={a:g for a,g in comp.groupby("acquisition_id")}
 for k,r in manifest.iterrows():
  c=by_comp.get(r.acquisition_id,pd.DataFrame(columns=comp.columns)); e=by_contacts.get(r.acquisition_id,pd.DataFrame(columns=contacts.columns))
  total=float(c.source_volume_mm3.sum()) if len(c) else 0.; groups=c.drop_duplicates("group_26") if len(c) else c
  for t in THRESH:
   keep=c[c.source_diameter_mm>=t].copy(); keep_ids=set(keep.component_6.astype(int)); keepg=groups[groups.group_diameter_mm>=t]
   va=float(keep.source_volume_mm3.sum()); vb=float(keepg.group_volume_mm3.sum())
   c6=len(keep); c26=len(keepg)
   rows.append(dict(protocol="A_independent_post_reconstruction",threshold_mm=t,acquisition_id=r.acquisition_id,participant_id=r.participant_id,
    count_6=c6,count_26=c26,absolute_count_difference=abs(c6-c26),relative_count_difference=(c6-c26)/max(c6,1),affected=int(c6!=c26),
    merger_groups=np.nan,source_components_in_mergers=np.nan,category_crossing_groups=np.nan,max_merger_multiplicity=np.nan,
    retained_volume_6_fraction=va/total if total else 1.,retained_volume_26_fraction=vb/total if total else 1.,common_retained_volume_fraction=np.nan,removed_volume_mm3=np.nan))
   # Connected components of the retained verified diagonal-contact graph equal
   # 26-components of the common mask after removal of complete 6-components.
   parent={i:i for i in keep_ids}
   def find(x):
    while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
    return x
   def union(a,b):
    ra,rb=find(a),find(b)
    if ra!=rb: parent[rb]=ra
   if keep_ids and len(e):
    for q in e[e.component_a.isin(keep_ids)&e.component_b.isin(keep_ids)].itertuples(): union(int(q.component_a),int(q.component_b))
   sets={}
   for i in keep_ids: sets.setdefault(find(i),[]).append(i)
   mg=part=cross=0; mmax=max((len(v) for v in sets.values()),default=0)
   vol=keep.set_index("component_6").source_volume_mm3.to_dict(); diam=keep.set_index("component_6").source_diameter_mm.to_dict()
   for ids in sets.values():
    if len(ids)>1:
     mg+=1; part+=len(ids); gd=equivalent_diameter_mm(sum(vol[i] for i in ids)); cross+=int(any(cat(gd)>cat(diam[i]) for i in ids))
   x6=len(keep_ids); x26=len(sets)
   rows.append(dict(protocol="B_common_6_reference_mask",threshold_mm=t,acquisition_id=r.acquisition_id,participant_id=r.participant_id,
    count_6=x6,count_26=x26,absolute_count_difference=abs(x6-x26),relative_count_difference=(x6-x26)/max(x6,1),affected=int(x6!=x26),
    merger_groups=mg,source_components_in_mergers=part,category_crossing_groups=cross,max_merger_multiplicity=mmax,
    retained_volume_6_fraction=np.nan,retained_volume_26_fraction=np.nan,common_retained_volume_fraction=va/total if total else 1.,removed_volume_mm3=total-va))
 df=pd.DataFrame(rows); df.to_csv(output/"per_acquisition_size_sensitivity.csv",index=False)
 summary=[]
 for (p,t),g in df.groupby(["protocol","threshold_mm"]):
  pg=g.groupby("participant_id").agg(affected=("affected","mean"),reldiff=("relative_count_difference","mean"))
  summary.append(dict(protocol=p,threshold_mm=t,n_acquisitions=len(g),affected_acquisitions=int(g.affected.sum()),affected_fraction=g.affected.mean(),
   mean_absolute_count_difference=g.absolute_count_difference.mean(),median_absolute_count_difference=g.absolute_count_difference.median(),acquisition_weighted_relative_difference=g.relative_count_difference.mean(),
   participant_weighted_affected_fraction=pg.affected.mean(),participant_weighted_relative_difference=pg.reldiff.mean(),merger_groups=g.merger_groups.sum(min_count=1),
   source_components_in_mergers=g.source_components_in_mergers.sum(min_count=1),category_crossing_groups=g.category_crossing_groups.sum(min_count=1),
   mean_common_volume_retained=g.common_retained_volume_fraction.mean(),mean_6_volume_retained=g.retained_volume_6_fraction.mean(),mean_26_volume_retained=g.retained_volume_26_fraction.mean()))
 s=pd.DataFrame(summary); s.to_csv(output/"size_sensitivity_summary.csv",index=False); return df,s

def overlap_graph(original,recon,spacing):
 mask=(original>0)&(recon>0); pairs=np.unique(np.stack([original[mask],recon[mask]],1),axis=0) if mask.any() else np.empty((0,2),int)
 om={i:set() for i in range(1,int(original.max())+1)}; rm={j:set() for j in range(1,int(recon.max())+1)}
 for i,j in pairs: om[int(i)].add(int(j)); rm[int(j)].add(int(i))
 one=[]
 vv=float(np.prod(spacing))
 for i,js in om.items():
  if len(js)==1:
   j=next(iter(js))
   if len(rm[j])==1:
    a=original==i; b=recon==j; inter=(a&b).sum(); union=(a|b).sum(); ca=np.asarray(ndi.center_of_mass(a))*spacing; cb=np.asarray(ndi.center_of_mass(b))*spacing
    va=a.sum()*vv; vb=b.sum()*vv
    one.append(dict(original_component=i,reconstructed_component=j,diameter_error_mm=equivalent_diameter_mm(vb)-equivalent_diameter_mm(va),relative_volume_error=(vb-va)/va,centroid_displacement_mm=float(np.linalg.norm(ca-cb)),object_iou=inter/union))
 return om,rm,one

def wp3(archive, manifest_path, selection, output):
 sel=pd.read_csv(selection)[["acquisition_id","participant_id"]].drop_duplicates()
 man=pd.read_csv(manifest_path).set_index("acquisition_id"); acq=[]; obj=[]
 for _,r in sel.iterrows():
  rec=man.loc[r.acquisition_id]; sem,spacing,_=read_segmentation_from_zip(archive,rec.segmentation_zip_member); orig,n0=reconstruct_instances(sem,connectivity=1); binary=orig>0
  for factor in (1.5,2):
   for method,order in (("nearest",0),("linear",1)):
    restored=rt(binary.astype(float),factor,order)>=.5; lab,n=ndi.label(restored,structure=SIX); om,rm,one=overlap_graph(orig,lab,np.asarray(spacing))
    merge=sum(len(v)>1 for v in rm.values()); frag=sum(len(v)>1 for v in om.values()); unmatched=sum(len(v)==0 for v in om.values()); new=sum(len(v)==0 for v in rm.values())
    complex_groups=sum(len(v)>1 and any(len(rm[j])>1 for j in v) for v in om.values())
    acq.append(dict(acquisition_id=r.acquisition_id,participant_id=r.participant_id,factor=factor,method=method,count_original=n0,count_reconstructed=n,
      signed_count_error=n-n0,absolute_count_error=abs(n-n0),mergers=merge,fragmentations=frag,unmatched_original=unmatched,new_components=new,complex_original_nodes=complex_groups,
      one_to_one_matches=len(one),mean_abs_diameter_error_mm=np.mean([abs(x["diameter_error_mm"]) for x in one]) if one else np.nan,
      median_abs_diameter_error_mm=np.median([abs(x["diameter_error_mm"]) for x in one]) if one else np.nan,
      mean_abs_relative_volume_error=np.mean([abs(x["relative_volume_error"]) for x in one]) if one else np.nan,
      mean_centroid_displacement_mm=np.mean([x["centroid_displacement_mm"] for x in one]) if one else np.nan,mean_object_iou=np.mean([x["object_iou"] for x in one]) if one else np.nan))
    for x in one: x.update(acquisition_id=r.acquisition_id,participant_id=r.participant_id,factor=factor,method=method)
    obj.extend(one)
 pd.DataFrame(acq).to_csv(output/"object_correspondence_summary.csv",index=False); pd.DataFrame(obj).to_csv(output/"one_to_one_component_metrics.csv",index=False)
 return pd.DataFrame(acq),pd.DataFrame(obj)

def main():
 parser = argparse.ArgumentParser(description=__doc__)
 parser.add_argument("archive", type=Path)
 parser.add_argument("manifest", type=Path)
 parser.add_argument("selection", type=Path)
 parser.add_argument("components", type=Path)
 parser.add_argument("diagonal_contacts", type=Path)
 parser.add_argument("output", type=Path)
 parser.add_argument("--authorized", action="store_true")
 args = parser.parse_args()
 if not args.authorized or args.output.resolve().is_relative_to(Path.cwd()):
  parser.error("Use a new approved output folder outside the checkout")
 args.output.mkdir(parents=True, exist_ok=False)
 size, resampling = (args.output / name for name in ("wp1_size_sensitivity", "wp3_resampling"))
 size.mkdir()
 resampling.mkdir()
 df, summary = wp1_graph(args.components, args.diagonal_contacts, args.manifest, size)
 acq, obj = wp3(args.archive, args.manifest, args.selection, resampling)
 log = dict(size_rows=len(df), resampling_acquisition_rows=len(acq), resampling_object_rows=len(obj), seed=SEED)
 (args.output / "execution_summary.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
 print(summary.to_string(index=False))


if __name__ == "__main__":
 main()
