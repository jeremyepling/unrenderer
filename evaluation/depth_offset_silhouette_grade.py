"""Grade frozen silhouette choices against the separately produced offset oracle receipt."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


def load(path):
    data = path.read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def discrimination(scores, improved):
    wins = [v for v, better in zip(scores, improved, strict=True) if better]
    rest = [v for v, better in zip(scores, improved, strict=True) if not better]
    if not wins or not rest:
        return None
    return mean((a > b) + .5 * (a == b) for a in wins for b in rest)


def grade(source, oracle):
    if not source["source_only"] or source["candidate_offsets"] != oracle["offsets_blocks"]:
        raise ValueError("Selector and oracle must share the same frozen bank")
    bank, fields = list(source["candidate_offsets"]), oracle["score_columns"]
    base = "offset_00"
    numeric = [k for k in fields if k != "registration"]
    result = {}
    for role, selections in source["folds"].items():
        references = {row["id"]: row for row in oracle["folds"][role]["frames"]}
        if {s["id"] for s in selections} != references.keys() or len(selections) != len(references):
            raise ValueError("Source and reference cohorts differ")
        by_policy = {}
        for policy in ("equal_ordinary", "equal_fixed", "raw_ordinary", "raw_fixed"):
            families = defaultdict(lambda: defaultdict(Counter))
            frames = []
            for s in selections:
                name = s["id"]
                r = references[name]
                choices = s["candidates"]
                if (s["family"] != r["family"] or s["frame_sha256"] != r["frame_sha256"]
                        or s["depth_sha256"] != r["depth_sha256"] or [c["key"] for c in choices] != bank
                        or any(c["applied_offset"] != r["offsets_blocks"][c["key"]] for c in choices)):
                    raise ValueError(f"Candidate join mismatch: {name}")
                outcomes = {k: dict(zip(fields, r["candidate_scores"][k][policy], strict=True)) for k in bank}
                keys = dict(affine=base, silhouette=s["selected_key"],
                            oracle_no_extra_increase=r["selected"][policy]["best_owner_id_no_extra_increase"])
                paired = {}
                for arm, key in keys.items():
                    paired[arm] = {k: outcomes[key][k] for k in numeric}
                    families[s["family"]][arm].update(paired[arm])
                controls = outcomes[base]
                usable = [c for c in choices if c["key"] != base and c["score"] is not None]
                auc = {}
                for target in ("own_id", "own", "own_id_no_extra_increase"):
                    metric = "own_id" if target == "own_id_no_extra_increase" else target
                    favorable = [(outcomes[c["key"]][metric] > controls[metric] and
                                  (target != "own_id_no_extra_increase" or outcomes[c["key"]]["extras"] <= controls["extras"]))
                                 for c in usable]
                    auc[target] = discrimination([c["score"] for c in usable], favorable)
                frames.append(dict(id=name, family=s["family"], chosen=keys, auc=auc, outcomes=paired))
            sums = {arm: sum((group[arm] for group in families.values()), Counter())
                    for arm in ("affine", "silhouette", "oracle_no_extra_increase")}
            auc_report = {}
            for target in frames[0]["auc"]:
                values = [row["auc"][target] for row in frames if row["auc"][target] is not None]
                auc_report[target] = dict(frames=len(values), mean_auc=mean(values) if values else None)
            by_policy[policy] = dict(totals=sums, within_image=auc_report, families=families, frames=frames)
        result[role] = by_policy
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "oracle", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    source, source_hash = load(args.source)
    oracle, oracle_hash = load(args.oracle)
    result = dict(source_sha256=source_hash, oracle_sha256=oracle_hash,
                  code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  auc_definition="Mean within-image pairwise AUC among nonzero candidates, favorable outcome "
                                 "strictly better than zero, .5 credit for ties. Images need both classes.",
                  folds=grade(source, oracle))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
