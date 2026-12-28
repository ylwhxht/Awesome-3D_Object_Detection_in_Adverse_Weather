# Survey website verification · 28 December 2026

[Project page](https://ylwhxht.github.io/Awesome-3D_Object_Detection_in_Adverse_Weather/) · [Bibliography](README.md#table-of-contents) · [Literature update](RESEARCH_UPDATE_2026-12-28.md)

## Survey and video

- The authors report acceptance by IEEE TPAMI. The full paper is forthcoming. The dates in the library refer to editorial updates. No publication date, volume, article number or DOI is inferred from the acceptance announcement.
- The byline follows the [video](https://ylwhxht.github.io/Awesome-3D_Object_Detection_in_Adverse_Weather/#video) at 00:02. Xun Huang and Xiaolu Chen contributed equally. Chenglu Wen is the corresponding author. The closing QR code resolves to the current project page.
- Figure 11 illustrates weather conditions across multiple comparisons. At 01:48–01:53 the image shows real fog, while Table 11 describes the ORR-Fog simulation on LiDAR with unchanged radar. The table reports AP for oriented boxes in bird’s-eye view. Table 10 reports 3D AP on SeeingThroughFog. Comparisons require matching tasks, training settings, dataset versions and IoU thresholds.
- The benchmark descriptions follow the captions in the video. This check did not reproduce model results or independently verify every table value against the accepted manuscript.

## Sources and attribution

The [K-Radar scenes](https://github.com/kaist-avelab/K-Radar/blob/main/docs/imgs/kradar_examples.png) and [detection animation](https://github.com/kaist-avelab/K-Radar/blob/main/docs/imgs/detection3.gif) come from Dong-Hee Paek, Seung-Hyun Kong and Kevin Tirta Wijaya, KAIST AVELab, NeurIPS 2022. The original animation shows 4D radar-only detections projected into camera and LiDAR views. See the [authors’ description and terms](https://github.com/kaist-avelab/K-Radar#license-and-commercialization-inquiries).

The library includes supporting work on simulation, denoising and cooperative perception. [V2X](https://www.transportation.gov/research-and-technology/how-connected-vehicles-work) enables communication. The LiDAR and radar track includes work using [Oxford Radar RobotCar](https://oxford-robotics-institute.github.io/radar-robotcar-dataset/), including scanning-radar and bird’s-eye-view detection.

## Selected corrections

| Record | Evidence and change |
| --- | --- |
| Surveys | Restored the source links for the [TIV survey](https://doi.org/10.1109/TIV.2022.3213796) and the [vehicle–infrastructure review](https://www.mdpi.com/1424-8220/24/2/374). |
| LiDAR filtering | Separated [ICUS 2022](https://doi.org/10.1109/ICUS55513.2022.9986567), [AdWeatherNet](https://doi.org/10.1109/VCIP63160.2024.10849938) and [AdverseNet](https://doi.org/10.1109/JSEN.2024.3505234). Only AdverseNet carries its [implementation](https://github.com/Naclzno/AdverseNet). |
| Publication metadata | Corrected [SCOPE](https://ekut-es.github.io/scope/) to ITSC 2024, [Dust De-Filtering](https://doi.org/10.1109/ACCESS.2024.3362804) to IEEE Access and [Label-Efficient Semantic Segmentation](https://doi.org/10.1109/LRA.2024.3396099) to IEEE Robotics and Automation Letters. |
| Resource ownership | Labeled the [MVDNet repository](https://github.com/qiank10/MVDNet) as a baseline for ST-MVDNet++. Linked [SAMFusion code](https://github.com/torc-ai/SamFusion) separately from the project page, and [SeeingThroughFog tools](https://github.com/princeton-computational-imaging/SeeingThroughFog) separately from [DENSE data](https://www.uni-ulm.de/in/mrm/forschung/datensaetze-1/dense-datasets/). |

## Counting and checks

The library has 251 distinct entries in 279 category listings across 10 tracks. Of these, 59 entries have code links and 26 have data links. Thirteen have both, giving 72 distinct entries with either kind of link. An entry can require registration, an agreement or an access request. Links to SDKs, baselines, pending releases and unavailable resources do not count toward the corresponding implementation or data filters.

Publication checks used DOI metadata, proceedings, publisher pages, preprints and authors’ project pages where available. Some publishers limit automated requests. A link check does not establish access to every file, permission to redistribute material or reproducibility of a method.

Run `node scripts/build.mjs` followed by `node scripts/check.mjs` to compare source entries, unique identifiers, track membership, resource labels, bylines and static assets. Browser checks cover desktop and mobile layouts, playback and chapter changes, filter counts, bookmarks and share links.

[Archived verification of the October version](https://github.com/ylwhxht/Awesome-3D_Object_Detection_in_Adverse_Weather/blob/b15393787b5f955c62842b90ef20d22dc337778b/VERIFICATION.md)
