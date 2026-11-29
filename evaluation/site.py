"""Render a static training report next to its scored experiment artifacts."""
import argparse
from html import escape
import json
from pathlib import Path


def table(headers, rows):
    heads = "".join(f"<th scope='col'>{escape(s)}</th>" for s in headers)
    body = "".join("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in row)+"</tr>" for row in rows)
    return f"<div class='scroll'><table><thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table></div>"


def render(folder):
    sections = []
    decoder_rows = []
    cohort_labels = {"validation": "Held-out families", "tiny-train": "Four-image memorization check",
                     "baseline": "Baseline screenshot panels",
                     "comparison": "Matched four-image checkpoint comparison",
                     "independent": "Independent votes", "affinity": "Ownership grouping",
                     "affinity-xyz": "Ownership grouping with position check",
                     "coordinate-fit": "Integer coordinate fit on four training images",
                     "frozen-transfer": "Four-image checkpoints on held-out families",
                     "coordinate-pilot": "Regression and classification on held-out families",
                     "relative-pilot": "Neighbor-offset training on held-out families"}
    for cohort, label in cohort_labels.items():
        if not (folder/cohort/"scores.json").exists():
            continue
        data = json.loads((folder/cohort/"scores.json").read_text())
        models = data["checkpoints"]
        last = models[-1]
        rows = [(m.get("label", m["checkpoint"]), f"{m['placement_f1']:.2%}", f"{m['typed_f1']:.2%}",
                 m["correct"], m["correct_id"], m["own"], m["own_id"], m["missing"], m["extras"])
                for m in models]
        if data.get("decoder") and cohort in ("independent", "affinity", "affinity-xyz"):
            decoder_rows.append((label, f"{last['placement_f1']:.2%}", f"{last['typed_f1']:.2%}",
                                 last["own_id"], last["missing"], last["extras"]))
        sections.append(f"<section id='{cohort}'><h2>{label}</h2><p>{len(last['frames'])} images · {len(set(r['family'] for r in last['frames']))} families</p>"+table(("Checkpoint", "Position F1", "Position + ID F1", "Position hits", "Typed hits", "Own position", "Own + ID", "Missing", "Extras"), rows))
        for img in sorted((folder/cohort).glob("*.png")):
            url = f"{cohort}/{escape(img.name)}"
            sections.append(f"<figure><a href='{url}'><img src='{url}' alt='Source and registered visible block outcomes for {escape(img.stem)}'></a><figcaption>{escape(img.stem)}</figcaption></figure>")
        rows = [(r["id"], r["correct"], r["own"], r["own_id"], r["missing"], r["extras"]) for r in last["frames"]]
        sections.append("<details><summary>Per-image results at final checkpoint</summary>"+table(("Frame", "Position hits", "Own position", "Own + ID", "Missing", "Extras"), rows)+"</details>")
        sections.append(f"<p><a href='{cohort}/scores.json'>Download scores and checkpoint hashes</a></p></section>")
    curve_file = folder/"curve.json"
    curve = json.loads(curve_file.read_text()) if curve_file.exists() else []
    if curve:
        fields = {"epoch": "Epoch", "material_background_ce": "Material and background cross-entropy",
                  "visible_xyz_smooth_l1": "Visible coordinate loss", "visible_xyz_ce": "Coordinate cross-entropy",
                  "owner_affinity_bce": "Block ownership loss"}
        columns = [key for key in fields if key in curve[0]]
        sections.append("<section><h2>Training losses</h2>"+table(
            [fields[key] for key in columns],
            [[round(row[key], 3) for key in columns] for row in curve])+"</section>")
    finding = folder/"finding.txt"
    summary_file = folder/"tables.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        sections[:0] = [f"<section><h2>{escape(item['title'])}</h2>"
                        f"<p>{escape(item['description'])}</p>"
                        + table(item["headers"], item["rows"]) + "</section>"
                        for item in summary]
    if decoder_rows:
        sections.insert(0, "<section><h2>Same weights, different decoders</h2>"+table(
            ("Decoder", "Position F1", "Position + ID F1", "Own + ID", "Missing", "Extras"),
            decoder_rows)+"</section>")
    if finding.exists():
        sections.insert(0, f"<section><h2>Scale-up decision</h2><p>{escape(finding.read_text(encoding='utf-8').strip())}</p><p><a href='RUN.md'>Run receipt</a></p></section>")
    navigation = "".join(f"<a href='#{key}'>{label}</a>" for key, label in cohort_labels.items()
                         if (folder/key/"scores.json").exists())
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>unrenderer · training review</title><style>
    *{box-sizing:border-box}body{background:#14181d;color:#e6edf3;font:16px/1.6 Inter,system-ui,sans-serif;margin:0}main{max-width:1120px;margin:auto;padding:32px 4vw}nav,a{color:#91c6ff}nav a{margin-right:18px}h1{font-size:clamp(32px,5vw,62px);line-height:1.05;margin:24px 0}h2{margin-bottom:0}section{border-top:1px solid #405161;margin:30px 0;padding-top:12px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px;text-align:left;border-bottom:1px solid #394450;white-space:nowrap}th,figcaption{color:#afc8dd}figure{margin:20px 0}img{width:100%;display:block;border-radius:4px}summary{cursor:pointer;color:#91c6ff}p{max-width:84ch}</style><main><nav><a href="../">unrenderer reports</a>""" + navigation + f"</nav><h1>{escape(folder.name)} training review</h1><p>Position hits count overlapping blocks after one translation. Own position also requires that the model’s supporting image sample belongs to that photographed block. Own + ID additionally requires the correct material.</p>"+ "".join(sections)+"</main></html>"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    folder = args.experiment
    (folder/"index.html").write_text(render(folder), encoding="utf-8")
    links = "".join(f"<li><a href='{escape(p.parent.name)}/'>{escape(p.parent.name)} training review</a></li>"
                    for p in sorted(folder.parent.glob("*/index.html"), reverse=True))
    (folder.parent/"index.html").write_text("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>unrenderer reports</title><body style='background:#14181d;color:#e6edf3;font:20px system-ui;padding:5vw'><h1>unrenderer training reports</h1><style>a{color:#91c6ff}</style><ul>"+links+"</ul></body></html>", encoding="utf-8")


if __name__ == "__main__":
    main()
