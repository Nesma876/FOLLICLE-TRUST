"""Repeat the fixed physical-subset selection using local metadata."""
import argparse
from pathlib import Path

import pandas as pd


def select_one_per_participant(meta,internal):
 merged=meta.merge(internal,on=["acquisition_id","participant_id"])
 chosen=[]
 quality_order=["Poor","Good","Missing","Bad"]
 for index,(pid,g) in enumerate(merged.groupby("participant_id",sort=True)):
  desired=quality_order[index%len(quality_order)]; candidates=g[g.image_quality==desired]
  if candidates.empty: candidates=g
  candidates=candidates.assign(mean_spacing=candidates[["spacing_z_mm","spacing_y_mm","spacing_x_mm"]].astype(float).mean(axis=1))
  candidates=candidates.sort_values(["mean_spacing","acquisition_id"],ascending=[index%2==0,True])
  chosen.append(candidates.iloc[0])
 return pd.DataFrame(chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path.cwd()):
        parser.error("Keep selection outputs outside the checkout")
    chosen = select_one_per_participant(pd.read_csv(args.metadata), pd.read_csv(args.manifest))
    chosen[["acquisition_id", "participant_id"]].to_csv(args.output, index=False, mode="x")
    print(f"Selected {len(chosen)} acquisitions")


if __name__ == "__main__":
    main()
