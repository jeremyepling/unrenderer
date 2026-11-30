# Where the frozen ruler found metric evidence

All 20 charts used by the frozen ruler passed the existing reference pitch test. Six of the 11 abstained views still contained at least one emitted chart that passed. The gate distinguishes a useful local measurement from enough consistent source evidence to set the depth of an entire image. This diagnostic reused the completed 24-view native run. [Scale comparison](NATIVE_SCALE.md)

![Same-family covered bridges with projected chart cells and accepted ruler witnesses](native-scale-chart-map.png)

The accepted covered bridge used one of eight emitted charts. At equal output, the multiplier recovered 33 photographed owners versus zero under affine and reduced extras from 353 to 243. Both arms placed zero photographed owners with the exact ID on this view. On the abstained covered bridge, 13 of 17 charts passed the reference pitch test, and the source gate reported insufficient independent texture support. All three decoded arms replayed the same 408 extras and zero photographed hits.

| Subset | Emitted charts | Charts with trusted signed-face observations | Charts passing the pitch and metric-error test | Views with at least one passing chart |
|---|---:|---:|---:|---:|
| All views | 144 | 133 | 63 | 19 of 24 |
| Accepted views | 80 | 78 | 41 | 13 of 13 |
| Abstained views | 64 | 55 | 22 | 6 of 11 |
| Charts actually used by the ruler | 20 | 20 | 20 | 13 |

At projected chart-cell centers that hit photographed cubes, 4,734 of 4,746 agreed with the signed reference normal at cosine ≥0.90. The used charts agreed at all 966 photographed centers. At strong texture cells, 78 charts met the minimum dominant-plane support. Of these, 71 had a unit-depth ratio, one had a 2× signature and one had a 3× signature. Both harmonic charts were rejected by the original source rules. The frozen reference test requires six owners on the dominant plane, at least 60% of the chart's sampled owners there, depth ratios concentrated within 8% of the candidate harmonic, and median absolute block-center error within half a block for a passing unit ruler.

The withheld-cell check uses nonfallback cells outside the trusted confidence and coverage criteria. It excludes owners with a trusted signed observation in that chart and every owner touched by the accepted frame's actual ruler witnesses. It found 68 charts with some owner-disjoint support, 33 with enough dominant-plane coverage, and 14 passing the same metric test. Two of the seven used charts with any such support passed. These are additional photographed owners on the already generated charts. The chart fitting inputs remain shared. [Per-frame chart geometry, gate decisions, and placement outcomes](native-scale-chart-audit.json)

## Reproduce

Use the exact original completed native scale score receipt and its source chart cache. The diagnostic verifies all chart-level source decisions before reading reference labels.

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$root = 'D:/MinecraftDatasets/visible-block-training-v1'
$torch = 'C:/code/minecraft/minecraft-image-reconstruction/runs/front100-pretrained-pilot/depth/venv/Scripts/python.exe'
$source = 'runs/native-scale-panel'
& $torch -m evaluation.native_scale_chart_audit --root $root --snapshot experiments/specialist-evidence/native-scale-panel.json --scores "$source/scores.json" --cache "$source/charts" --camera-run ../camera-relative/runs/camera-pilot --out "$source/chart-audit.json" --overlay "$source/chart-map.png"
```
