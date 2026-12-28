# 3D Object Detection for Autonomous Driving under Adverse Weather Conditions: A Review and Outlook

> **Accepted by IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI).** The full paper will be available soon.

Xun Huang<sup>&#42;</sup> · Xiaolu Chen<sup>&#42;</sup> · Hongwei Lin · Chenghao Qian · Qiming Xia · Shijia Zhao · Weixin Li · Chenglu Wen<sup>†</sup> · Cheng Wang<br>
<sup>&#42;</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Corresponding author

**[Project homepage](https://ylwhxht.github.io/Awesome-3D_Object_Detection_in_Adverse_Weather/)** · **[Watch the video (2:18)](https://ylwhxht.github.io/Awesome-3D_Object_Detection_in_Adverse_Weather/#video)** · **[Paper list](#table-of-contents)** · **[Latest additions](https://ylwhxht.github.io/Awesome-3D_Object_Detection_in_Adverse_Weather/?view=latest#library)** · **[Suggest a paper](https://github.com/ylwhxht/Awesome-3D_Object_Detection_in_Adverse_Weather/issues/new)**

This repository accompanies our survey of 3D object detection in rain, fog, snow and other adverse weather. The [interactive library](https://ylwhxht.github.io/Awesome-3D_Object_Detection_in_Adverse_Weather/#library) covers LiDAR, camera, radar and cooperative perception. You can filter entries by topic, year or resource type and export a reading list. The library also includes preprints and supporting methods. A resource link may require registration or approval. See the [verification notes](VERIFICATION.md).

<p align="center">
  <img src="./images/detection.gif" alt="3D object detection in varied weather from the K-Radar dataset" width="1000">
  <br>
  <sub><a href="https://github.com/kaist-avelab/K-Radar/blob/main/docs/imgs/detection3.gif">K-Radar 4D radar-only detections</a> projected onto camera and LiDAR views. Dong-Hee Paek, Seung-Hyun Kong and Kevin Tirta Wijaya (KAIST AVELab, NeurIPS 2022). <a href="https://github.com/kaist-avelab/K-Radar#license-and-commercialization-inquiries">Source and terms</a>.</sub>
</p>

**Video benchmarks (01:31–02:02).** The “Real fog” image at 01:50 illustrates weather conditions (Fig. 11). The ORR-Fog test simulates fog on LiDAR and leaves radar unchanged (Table 11). Its bird’s-eye-view AP and the 3D AP in SeeingThroughFog (Table 10) measure different tasks.

## Literature updates

**December 28, 2026** · 251 papers and resources across 10 research tracks. The literature update added **35 works** and revised **21 existing records**. A subsequent [source audit](VERIFICATION.md) corrected additional attributions and resource labels. See the [annotated update](RESEARCH_UPDATE_2026-12-28.md) for sources, scope and release status. Previous updates cover [November](RESEARCH_UPDATE_2026-11-30.md) and [October](RESEARCH_UPDATE_2026-10-12.md).

Each work counts once even when it appears in several sections. Year headings follow the publication or online record. Preprints, author-reported acceptances and pending code releases are labeled separately.

<details>
<summary>Update log</summary>

* [2025.3.8] Released the first bibliography on 3D object detection in adverse weather.
* [2025.4.20] Updated.
* [2026.3.26] Updated with recent 2025-2026 papers.
* [2026.4.29] Updated papers.
* [2026.6.4] Added recent 2026 papers/preprints on adverse-weather datasets, LiDAR simulation/restoration, multimodal detection, radar-camera detection, and LiDAR-radar fusion.
* [2026.10.12] Updated papers and resource links.
* [2026.11.30] Updated papers and resource links.
* [2026.12.28] Announced the acceptance of our survey by IEEE TPAMI. The full paper will be available soon. Added 35 works and updated 21 records.

</details>

## <a id="table-of-contents">📚 Table of Contents </a>
* [Survey](#surveys)
* [Dataset](#dataset)
* [Weather Quantitative Analysis](#eva)
* [LiDAR Adverse Weather Simulation](#sim)
* [LiDAR Denoiser](#lidarde)
* [LiDAR/Camera-based Detector](#lidar)
* [Radar Detection and Fusion](#radar)
* [LiDAR and Radar Fusion (Including Scanning Radar)](#l3r)
* [LiDAR and 4D Radar Fusion](#l4r)
* [with Cooperative Perception](#icp)
## <a id="surveys"> Surveys <a href="#table-of-contents">🔝</a> </a>



### *2022*

* **3D Object Detection for Autonomous Driving: A Survey**                  
Pattern Recognition 2022                  
[[paper](https://arxiv.org/abs/2106.10823)]  



### *2023*

* **Perception and Sensing for Autonomous Vehicles Under Adverse Weather Conditions: A Survey**<br> <!-- id:2e2e23b8b8a8 -->
ISPRS Journal of Photogrammetry and Remote Sensing 2023<br>
[[paper](https://doi.org/10.1016/j.isprsjprs.2022.12.021)] [[arXiv](https://arxiv.org/abs/2112.08936)]

* **Performance and Challenges of 3D Object Detection Methods in Complex Scenes for Autonomous Driving**<br> <!-- id:b3d52683cf8b -->
TIV 2023                  
[[paper](https://doi.org/10.1109/TIV.2022.3213796)]

* **Survey on LiDAR Perception in Adverse Weather Conditions**                  
IV 2023                  
[[paper](https://arxiv.org/abs/2304.06312)]     




### *2024*

* **Perception Methods for Adverse Weather Based on Vehicle Infrastructure Cooperation System: A Review**<br> <!-- id:f26bac03e60a -->
Sensors 2024                  
[[paper](https://www.mdpi.com/1424-8220/24/2/374)]

* **Robustness-Aware 3D Object Detection in Autonomous Driving: A Review and Outlook**                  
TITS 2024                  
[[paper](https://ieeexplore.ieee.org/abstract/document/10637966)]   
 

### *2025*


* **4D mmWave Radar for Sensing Enhancement in Adverse Environments: Advances and Challenges**<br> <!-- id:f86ccbff0b8a -->
IEEE ITSC 2025<br>
[[paper](https://doi.org/10.1109/ITSC60802.2025.11423145)] [[arXiv](https://arxiv.org/abs/2503.24091)] [[paper list](https://github.com/XiangyPeng/4D-mmWave-Radar-in-Adverse-Environments)]

* **LiDAR Denoising Methods in Adverse Environments: A Review**<br> <!-- id:ebae5b675872 -->
IEEE Sensors Journal 2025<br>
[[paper](https://ieeexplore.ieee.org/abstract/document/10839256)]

* **Overview of object detection methods based on LiDAR point cloud under adverse weather conditions**                  
Chinese Journal of Engineering 2025                  
[[paper](https://cje.ustb.edu.cn/en/article/doi/10.13374/j.issn2095-9389.2024.05.27.002)]

* **Point cloud processing under adverse weather: a survey of datasets, enhancement, and denoising methods**<br> <!-- added:2026.12.28 -->
Signal, Image and Video Processing 2025<br>
[[paper](https://doi.org/10.1007/s11760-025-04352-9)]

### *2026*

* **From Clear to Adverse: A Survey of All-Weather LiDAR Semantic Segmentation for Autonomous Driving**<br> <!-- id:b377e1bab24e -->
Artificial Intelligence for Transportation 2026<br>
[[paper](https://www.sciencedirect.com/science/article/abs/pii/S3050860626000165)]

* **Research Progress of Four-Dimensional Radar for Target Detection**                  
Computers and Electrical Engineering 2026                  
[[paper](https://www.sciencedirect.com/science/article/pii/S0045790626001503)]

* **The Static Fusion Paradox: A Degradation-Centric Survey of Multimodal Perception in Adverse Weather**<br>
IEEE IV 2026<br>
[[paper](https://doi.org/10.1109/IV66570.2026.11624098)]

* **AI-Driven Automotive Lidar Perception in Fog: A Systematic Review from Optical Degradation to Robust Object Detection**<br>
ICCSC 2026<br>
[[paper](https://doi.org/10.1109/ICCSC71566.2026.11650404)]

* **Adverse-Weather LiDAR Point Cloud Filtering and Restoration for Intelligent Vehicles: Methods, Benchmarks, and Deployment Challenges**<br> <!-- added:2026.12.28 -->
IEEE Access 2026<br>
[[paper](https://doi.org/10.1109/ACCESS.2026.3765726)]

* **A Systematic Review of Influences and Test Methodologies: Evaluating the Impact of Adverse Weather Conditions on Perception Systems for Intelligent Vehicles**<br> <!-- added:2026.12.28 -->
IEEE Internet of Things Journal 2026<br>
[[paper](https://doi.org/10.1109/JIOT.2026.3705957)]

----
## <a id="dataset"> Datasets <a href="#table-of-contents">🔝</a> 

### *2020*

 * **[DENSE(STF)]: Seeing Through Fog Without Seeing Fog: Deep Multimodal Sensor Fusion in Unseen Adverse Weather**                  
CVPR 2020                  
[[paper](https://arxiv.org/abs/1902.08913)] [[data](https://www.uni-ulm.de/in/mrm/forschung/datensaetze-1/dense-datasets/)]

 * **[WOD-DA]: Waymo Open Dataset Domain Adaptation**                  
2020                  
[[data](https://waymo.com/open/challenges/2020/domain-adaptation/)]

### *2021*

* **[CADC]: Canadian Adverse Driving Conditions Dataset**                  
IJRR 2021                  
[[paper](https://arxiv.org/abs/2001.10117)] [[data](https://github.com/mpitropov/cadc_devkit)]

* **RADIATE: A Radar Dataset for Automotive Perception in Bad Weather**<br>
ICRA 2021; radar BEV bounding boxes<br>
[[paper](https://arxiv.org/abs/2010.09076)]

### *2022*

* **[K-Radar]: K-Radar: 4D Radar Object Detection for Autonomous Driving in Various Weather Conditions**<br>
NeurIPS 2022<br>
[[paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/185fdf627eaae2abab36205dcd19b817-Paper-Datasets_and_Benchmarks.pdf)] [[code&data](https://github.com/kaist-avelab/K-Radar)]

* **Ithaca365: Dataset and Driving Perception under Repeated and Challenging Weather Conditions**<br>
CVPR 2022<br>
[[paper](https://arxiv.org/abs/2208.01166)] [[project](https://ithaca365.mae.cornell.edu/)] [[SDK](https://github.com/cdiazruiz/ithaca365-devkit)]

### *2023*

* **[WADS]: Winter adverse driving dataset for autonomy in inclement winter weather**                  
Optical Engineering 2023                  
[[paper](https://www.spiedigitallibrary.org/journals/optical-engineering/volume-62/issue-3/031207/Winter-adverse-driving-dataset-for-autonomy-in-inclement-winter-weather/10.1117/1.OE.62.3.031207.full)] [[code&data](https://bitbucket.org/autonomymtu/wads/src/master/)]

* **Boreas: A Multi-Season Autonomous Driving Dataset**<br>
International Journal of Robotics Research 2023; annotation coverage varies by task/split<br>
[[paper](https://arxiv.org/abs/2203.10168)] [[project](https://www.boreas.utias.utoronto.ca/)] [[SDK](https://github.com/utiasASRL/pyboreas)]

* **aiMotive Dataset: A Multimodal Dataset for Robust Autonomous Driving with Long-Range Perception**<br>
ICLR Workshop on Scene Representations for Autonomous Driving 2023<br>
[[paper](https://arxiv.org/abs/2211.09445)] [[project (data unavailable)](https://github.com/aimotive/aimotive_dataset)]

### *2024*

* **Is Your LiDAR Placement Optimized for 3D Scene Understanding?**                  
NIPS 2024                  
[[paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/3dbb8b6b5576b85afb3037e9630812dc-Paper-Conference.pdf)] [[code&data](https://github.com/ywyeli/Place3D)]

* **[SemanticSpray++]: SemanticSpray++: A Multimodal Dataset for Autonomous Driving in Wet Surface Conditions**<br>
IV 2024<br>
[[paper](https://ieeexplore.ieee.org/abstract/document/10588458)] [[code&data](https://semantic-spray-dataset.github.io/)]

* **MultiCorrupt: A Multi-Modal Robustness Dataset and Benchmark of LiDAR-Camera Fusion for 3D Object Detection**<br>
IEEE IV 2024<br>
[[paper](https://arxiv.org/abs/2402.11677)] [[code & data](https://github.com/ika-rwth-aachen/MultiCorrupt)]

* **MSU-4S - The Michigan State University Four Seasons Dataset**<br>
CVPR 2024<br>
[[paper](https://openaccess.thecvf.com/content/CVPR2024/html/Kent_MSU-4S_-_The_Michigan_State_University_Four_Seasons_Dataset_CVPR_2024_paper.html)] [[project & data](https://www.egr.msu.edu/waves/msu4s/)]

* **MAN TruckScenes: A multimodal dataset for autonomous trucking in diverse conditions**<br>
NeurIPS 2024 (Datasets and Benchmarks)<br>
[[paper](https://arxiv.org/abs/2407.07462)] [[SDK](https://github.com/TUMFTM/truckscenes-devkit)] [[data](https://registry.opendata.aws/man-truckscenes/)]

* **[DBSPRY]: Navigating on Adverse Weather: Enhancing LiDAR-Based Detection with the DBSPRY Dataset**<br> <!-- added:2026.12.28 -->
IEEE ITSC 2024<br>
[[paper](https://doi.org/10.1109/ITSC58415.2024.10920224)]

* **[SCOPE]: SCOPE: A Synthetic Multi-Modal Dataset for Collective Perception Including Physical-Correct Weather Conditions**<br> <!-- id:bf623e379a27 -->
IEEE ITSC 2024<br>
[[paper](https://ieeexplore.ieee.org/document/10920280/)] [[code&data](https://ekut-es.github.io/scope/)]

### *2025*

* **[CADC+]: How Hard is Snow? A Paired Domain Adaptation Dataset for Clear and Snowy Weather: CADC+**<br> <!-- id:a0e81615ce54 -->
IEEE IV 2025<br>
[[paper](https://doi.org/10.1109/IV64158.2025.11097651)] [[arXiv](https://arxiv.org/abs/2506.16531)] [[data](https://uwaterloo.ca/waterloo-intelligent-systems-engineering-lab/cadc-plus)]

* **[V2X-R]: V2X-R: Cooperative LiDAR-4D Radar Fusion with Denoising Diffusion for 3D Object Detection**<br>
CVPR 2025<br>
[[paper](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_V2X-R_Cooperative_LiDAR-4D_Radar_Fusion_with_Denoising_Diffusion_for_3D_CVPR_2025_paper.html)] [[code&data](https://github.com/ylwhxht/V2X-R)]

* **[V2XScenes]: V2XScenes: A Multiple Challenging Traffic Conditions Dataset for Large-Range Vehicle-Infrastructure Collaborative Perception**<br>
ICCV 2025<br>
[[paper](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_V2XScenes_A_Multiple_Challenging_Traffic_Conditions_Dataset_for_Large-Range_Vehicle-Infrastructure_ICCV_2025_paper.html)]

* **[CoInfra]: CoInfra: A Large-Scale Cooperative Infrastructure Perception System and Dataset for Vehicle-Infrastructure Cooperation in Adverse Weather**                  
arXiv 2025 (preprint)<br>
[[paper](https://arxiv.org/abs/2507.02245)] [[code&data](https://github.com/NingMingHao/CoInfra)] [[data](https://huggingface.co/datasets/MinghaoNing/CoInfra)]

* **MSC-Bench: Benchmarking and Analyzing Multi-Sensor Corruption for Driving Perception**<br>
ICME 2025<br>
[[paper](https://arxiv.org/abs/2501.01037)] [[project](https://msc-bench.github.io/)]

* **Adver-City: Open-Source Multi-Modal Dataset for Collaborative Perception Under Adverse Weather Conditions**<br>
ITSC 2025<br>
[[paper](https://doi.org/10.1109/ITSC60802.2025.11423805)] [[arXiv](https://arxiv.org/abs/2410.06380)] [[code & data](https://github.com/QUARRG/Adver-City)] [[project](https://labs.cs.queensu.ca/quarrg/datasets/adver-city/)]

* **[RoboBEV]: Benchmarking and Improving Bird's Eye View Perception Robustness in Autonomous Driving**<br>
IEEE TPAMI 2025<br>
[[paper](https://arxiv.org/abs/2405.17426)] [[code & data](https://github.com/worldbench/RoboBEV)]

* **V2X-Radar: A Multi-modal Dataset with 4D Radar for Cooperative Perception**<br>
NeurIPS 2025 (Spotlight)<br>
[[paper](https://arxiv.org/abs/2411.10962)] [[code & data](https://github.com/yanglei18/V2X-Radar)] [[proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a501f3238029713afdad57ce7924667a-Abstract-Datasets_and_Benchmarks_Track.html)] [[data](https://huggingface.co/datasets/yanglei18/V2X-Radar)]

* **S2R-Bench: A Sim-to-Real Evaluation Benchmark for Autonomous Driving**<br>
Scientific Data 2025<br>
[[paper](https://arxiv.org/abs/2505.18631)] [[code & data (by request)](https://github.com/adept-thu/S2R-Bench)]

### *2026*

* **[IQA3D]: Weather-Robust LiDAR Perception: Point Cloud Restoration from Adverse Weather**                  
AAAI 2026                  
[[paper](https://ojs.aaai.org/index.php/AAAI/article/view/37873)]

* **[LiSmoke]: Physically-Based LiDAR Smoke Simulation for Robust 3D Object Detection**                  
AAAI 2026                  
[[paper](https://ojs.aaai.org/index.php/AAAI/article/view/38348)]

* **[URScenes]: URScenes: A Multi-scenario Dataset for Unstructured Road Environments**<br>
CVPR 2026<br>
[[paper](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_URScenes_A_Multi-scenario_Dataset_for_Unstructured_Road_Environments_CVPR_2026_paper.html)]

* **[LADS]: ReaLiTy and LADS: A Unified Framework and Dataset Suite for LiDAR Adaptation Across Sensors and Adverse Weather Conditions**<br>
arXiv 2026 (preprint)<br>
[[paper](https://arxiv.org/abs/2604.10213)] [[project](https://voodooed.github.io/ReaLiTy/)] [[code](https://github.com/voodooed/ReaLiTy-Framework)]

* **[OPV2V-R / Adver-City-R]: 4-D Radar Meets LiDAR and Camera: Cooperative Perception under Adverse Weather**<br>
CVPR Workshops (DriveX) 2026<br>
[[paper](https://openaccess.thecvf.com/content/CVPR2026W/DriveX/html/Yazgan_4-D_Radar_Meets_LiDAR_and_Camera_Cooperative_Perception_under_Adverse_CVPRW_2026_paper.html)] [[data & simulation tools](https://github.com/fzi-forschungszentrum-informatik/SlimComm)]

* **DSERT-RoLL: Robust Multi-Modal Perception for Diverse Driving Conditions with Stereo Event-RGB-Thermal Cameras, 4D Radar, and Dual-LiDAR**<br>
CVPR 2026<br>
[[paper](https://openaccess.thecvf.com/content/CVPR2026/html/Cho_DSERT-RoLL_Robust_Multi-Modal_Perception_for_Diverse_Driving_Conditions_with_Stereo_CVPR_2026_paper.html)] [[code](https://github.com/Chohoonhee/DSERT-RoLL-3DOD)] [[visualization](https://github.com/jeongyh98/DSERT-RoLL-Dataset)] [[data](https://huggingface.co/datasets/jeongyh98/DSERT-RoLL)] [[project](https://jeongyh98.github.io/dsert-roll/)]

* **FogDrive: A Multi-Modal Synthetic Driving Dataset for Perception under Graded Fog**<br>
arXiv 2026 (preprint; data release announced)<br>
[[paper](https://arxiv.org/abs/2607.22698)]

* **Snowy Scenes: A Multimodal Multitask Dataset Toward Snow-Tonomous Vehicles**<br>
IEEE Robotics and Automation Letters 2026<br>
[[paper](https://doi.org/10.1109/LRA.2026.3717187)] [[project & data](https://sporsho.github.io/SnowyScenes.html)]

* **SV2V-RSim: A Comprehensive Benchmark for Self-Selective V2V Cooperative Perception with Near-Realistic Data**<br>
arXiv 2026 (preprint, training data available, evaluation code pending)<br>
[[paper](https://arxiv.org/abs/2609.32863)] [[data (training only)](https://huggingface.co/datasets/RainyWu/SV2V-RSim)]

* **[Fog-FWL]: Fog-FWL: A Large-Scale Full-Waveform LiDAR Dataset for Recovering Fog-Hidden Objects**<br>
arXiv 2026 (preprint; data/simulator release announced)<br>
[[paper](https://arxiv.org/abs/2611.16742)]

* **Foundation-Model-Generated Adverse Weather Benchmark for 3D Object Detection Robustness**<br>
IEEE Open Journal of Intelligent Transportation Systems 2026<br>
[[paper](https://doi.org/10.1109/OJITS.2026.3756099)] [[code](https://github.com/ibrahim-radwan/3D-Object-Detection-Adverse-Weather)]

* **[HeightFusion++]: Towards Roadside Multi-modal Fusion under Challenging Weather: A Large-scale Real-World Dataset and Robust Cooperative Perception Method**<br>
Scientific Data 2026<br>
[[paper](https://doi.org/10.1038/s41597-026-08810-y)] [[data (intersections)](https://doi.org/10.6084/m9.figshare.34554918)] [[data (road)](https://doi.org/10.6084/m9.figshare.34556145)]

* **[REHEARSE-3D]: REHEARSE-3D: A Multi-Modal Emulated Rain Dataset for 3D Point Cloud De-Raining**<br>
Sensors 2026<br>
[[paper](https://doi.org/10.3390/s26020728)] [[project & data (real only)](https://sporsho.github.io/REHEARSE3D)]

* **[4DRAIN]: K-Radar+: 4D Radar Raw ADC Dataset and Array-Informed Network for Autonomous Driving**<br> <!-- added:2026.12.28 -->
arXiv 2026 (preprint, data and code announced)<br>
[[paper](https://arxiv.org/abs/2612.25174)]

----
## <a id="eva"> Weather Quantitative Analysis<a href="#table-of-contents">🔝</a> 

### *2009*

* **Performance of Laser and Radar Ranging Devices in Adverse Environmental Conditions**<br> <!-- id:9744c9fac476 -->
Journal of Field Robotics 2009                  
[[paper](https://doi.org/10.1002/rob.20310)]
### *2018*

* **A Benchmark for Lidar Sensors in Fog: Is Detection Breaking Down?**                  
IV 2018                  
[[paper](https://arxiv.org/pdf/1912.03251)]

### *2020*

* **Analysis of automotive lidar sensor model considering scattering effects in regional rain environments**<br> <!-- id:88b675c105f2 -->
IEEE Access 2020<br>
[[paper](https://ieeexplore.ieee.org/document/9097838/)]
### *2021*

* **A Quantitative Analysis of Point Clouds from Automotive Lidars Exposed to Artificial Rain and Fog**                  
Atmosphere 2021                  
[[paper](https://www.mdpi.com/2073-4433/12/6/738)]
### *2022*

* **Measuring the Influence of Environmental Conditions on Automotive Lidar Sensors**                  
Sensors 2022                  
[[paper](https://www.mdpi.com/1424-8220/22/14/5266)]  

* **Camera and LiDAR analysis for 3D object detection in foggy weather conditions**                  
ICPRS 2022                  
[[paper](https://ieeexplore.ieee.org/abstract/document/9854073)]  
### *2023*


* **Benchmarking Robustness of 3D Object Detection to Common Corruptions in Autonomous Driving**                  
CVPR 2023                  
[[paper](https://arxiv.org/abs/2303.11040)] [[code](https://github.com/thu-ml/3D_Corruptions_AD)]  
### *2024*

* **MultiCorrupt: A Multi-Modal Robustness Dataset and Benchmark of LiDAR-Camera Fusion for 3D Object Detection**<br>
IEEE IV 2024<br>
[[paper](https://arxiv.org/abs/2402.11677)] [[code & data](https://github.com/ika-rwth-aachen/MultiCorrupt)]

* **[DBSPRY]: Navigating on Adverse Weather: Enhancing LiDAR-Based Detection with the DBSPRY Dataset**<br> <!-- added:2026.12.28 -->
IEEE ITSC 2024<br>
[[paper](https://doi.org/10.1109/ITSC58415.2024.10920224)]

### *2025*

* **MSC-Bench: Benchmarking and Analyzing Multi-Sensor Corruption for Driving Perception**<br>
ICME 2025<br>
[[paper](https://arxiv.org/abs/2501.01037)] [[project](https://msc-bench.github.io/)]

* **[RoboBEV]: Benchmarking and Improving Bird's Eye View Perception Robustness in Autonomous Driving**<br>
IEEE TPAMI 2025<br>
[[paper](https://arxiv.org/abs/2405.17426)] [[code & data](https://github.com/worldbench/RoboBEV)]

* **S2R-Bench: A Sim-to-Real Evaluation Benchmark for Autonomous Driving**<br>
Scientific Data 2025<br>
[[paper](https://arxiv.org/abs/2505.18631)] [[code & data (by request)](https://github.com/adept-thu/S2R-Bench)]

* **Low-Latency LiDAR Data Quality Monitoring for ADAS Under Adverse Weather Conditions**<br> <!-- added:2026.12.28 -->
IEEE ITSC 2025<br>
[[paper](https://doi.org/10.1109/ITSC60802.2025.11423081)]

* **Evaluating the Impact of Weather-Induced Sensor Occlusion on BEVFusion for 3D Object Detection**<br> <!-- added:2026.12.28 -->
IEEE ICVES 2025 (simulated occlusion)<br>
[[paper](https://doi.org/10.1109/ICVES65691.2025.11376003)] [[arXiv](https://arxiv.org/abs/2511.04347)]

* **Rain Reflectivity Distribution and Detectability in Automotive Radar**<br> <!-- added:2026.12.28 -->
IEEE ITSC 2025<br>
[[paper](https://doi.org/10.1109/ITSC60802.2025.11423144)]

### *2026*

* **[MuFoRa]: MuFoRa: A Multimodal Dataset and the Impact of Adverse Weather on Camera and LiDAR**                  
SN Computer Science 2026                  
[[paper](https://doi.org/10.1007/s42979-026-04976-9)] [[data](https://doi.org/10.5281/zenodo.14175611)]

* **Beyond the Snowflakes: Disentangling Weather Effects from Confounding Meta-Factors in LiDAR Object Detection**<br>
IROS 2026<br>
[[paper](https://doi.org/10.1109/IROS61738.2026.11776890)] [[arXiv](https://arxiv.org/abs/2610.13891)] [[data (WADS-3D)](https://digitalcommons.mtu.edu/wads-3d/)] [[author project](https://yimingyang-mtu.github.io/publication/2026-03-02-IEEE-IROS)]

* **Perception Characteristics Distance: Measuring Stability and Robustness of Perception System in Dynamic Conditions under a Certain Decision Rule**<br>
CVPR 2026; supporting weather analysis, image-based detection evaluation<br>
[[paper](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Perception_Characteristics_Distance_Measuring_Stability_and_Robustness_of_Perception_System_CVPR_2026_paper.html)]

* **Foundation-Model-Generated Adverse Weather Benchmark for 3D Object Detection Robustness**<br>
IEEE Open Journal of Intelligent Transportation Systems 2026<br>
[[paper](https://doi.org/10.1109/OJITS.2026.3756099)] [[code](https://github.com/ibrahim-radwan/3D-Object-Detection-Adverse-Weather)]

* **Reading the Fog: Real-Time LiDAR-Based Detection Range Estimation for Autonomous Vehicles in Adverse Weather**<br>
Sensors 2026<br>
[[paper](https://doi.org/10.3390/s26206623)]

* **Experimental Investigation into the Effects of Fog on LiDAR Beams**<br>
IEEE MetroAutomotive 2026<br>
[[paper](https://doi.org/10.1109/MetroAutomotive69354.2026.11644653)]

* **Geometric and Radiometric Enhancements of Vehicles in LiDAR Point Clouds with Snow Accumulation**<br>
IEEE MetroAutomotive 2026<br>
[[paper](https://doi.org/10.1109/MetroAutomotive69354.2026.11644647)]

* **Effect of Snow on Automotive LiDAR Perception Under Controlled Climatic Chamber Conditions**<br>
Applied Sciences 2026<br>
[[paper](https://doi.org/10.3390/app16042089)]

* **A Multivariable Model for Predicting Automotive LiDAR Visibility Under Driving-In-Rain Conditions**<br>
Applied Sciences 2026<br>
[[paper](https://doi.org/10.3390/app16041835)]

* **Analysis and empirical modeling of rain clutter for automotive radar validation**<br>
International Journal of Microwave and Wireless Technologies 2026<br>
[[paper](https://doi.org/10.1017/S1759078726103055)]

* **Effect of Particle Size Distribution on LiDAR-Based 3D Object Detection Under Adverse Weather**<br> <!-- id:7f5de1b4ccc8 -->
IEEE Transactions on Intelligent Vehicles 2026<br>
[[paper](https://doi.org/10.1109/TIV.2026.3733542)] [[earlier fog study](https://arxiv.org/abs/2408.01085)]

* **Automotive Imaging Radars under Adverse Weather: Sensor Performance and Model Evaluation**<br> <!-- added:2026.12.28 -->
IEEE RadarConf 2026<br>
[[paper](https://doi.org/10.1109/RadarConf2663773.2026.11674905)]

* **Simulation and Validation Study of Rain Scattering Effects in 77 GHz Automotive Radar**<br> <!-- added:2026.12.28 -->
EuCAP 2026<br>
[[paper](https://doi.org/10.23919/EuCAP68105.2026.11612498)]

* **Comparative Analysis of Sensor Performance in Autonomous Vehicles: Evaluating RGB, Thermal Cameras, and LiDAR Under Adverse Weather Conditions**<br> <!-- added:2026.12.28 -->
IEEE Access 2026<br>
[[paper](https://doi.org/10.1109/ACCESS.2026.3698749)]

* **Experimental Evaluation of LiDAR Perception Robustness in Adverse Weather in Autonomous Vehicles**<br> <!-- added:2026.12.28 -->
ICCSC 2026 (simulation)<br>
[[paper](https://doi.org/10.1109/ICCSC71566.2026.11650518)]

* **Image-based and LiDAR BEV-based Representations for Object Detection under Real Adverse Weather Conditions**<br> <!-- added:2026.12.28 -->
JCSSE 2026 (image and BEV detection)<br>
[[paper](https://doi.org/10.1109/JCSSE68839.2026.11597042)]

* **Validated LiDAR Weather Models for Testing Automated Vehicles under Harsh Environmental Conditions**<br> <!-- added:2026.12.28 -->
IEEE Open Journal of Vehicular Technology 2026<br>
[[paper](https://doi.org/10.1109/OJVT.2026.3765867)]

----
## <a id="sim"> LiDAR Adverse Weather Simulation<a href="#table-of-contents">🔝</a> 
### *2018*

* **[FogSimulation]: A Benchmark for Lidar Sensors in Fog: Is Detection Breaking Down?**                  
IV 2018                  
[[paper](https://arxiv.org/pdf/1912.03251)]
### *2020*

 * **[Fog Simulation]: Seeing Through Fog Without Seeing Fog: Deep Multimodal Sensor Fusion in Unseen Adverse Weather**                  
CVPR 2020                  
[[paper](https://arxiv.org/abs/1902.08913)] [[evaluation tools](https://github.com/princeton-computational-imaging/SeeingThroughFog)]
### *2021*

 * **[Fog Simulation]: Fog Simulation on Real LiDAR Point Clouds for 3D Object Detection in Adverse Weather**                  
ICCV 2021                  
[[paper](https://openaccess.thecvf.com/content/ICCV2021/html/Hahner_Fog_Simulation_on_Real_LiDAR_Point_Clouds_for_3D_Object_ICCV_2021_paper.html)] [[code](https://github.com/MartinHahner/LiDAR_fog_sim)]

### *2022*

 * **[Snow Simulation]: LiDAR Snowfall Simulation for Robust 3D Object Detection**<br>
CVPR 2022                  
[[paper](https://arxiv.org/abs/2203.15118)] [[code](https://github.com/SysCV/LiDAR_snow_sim)]    

* **[Spray Simulation]: Reconstruction and Synthesis of Lidar Point Clouds of Spray**                  
RAL 2022                  
[[paper](https://ieeexplore.ieee.org/abstract/document/9705289)] [[code](https://github.com/Wachemanston/Reconstruction-and-Synthesis-of-Lidar-Point-Clouds-of-Spray)]  
### *2023*

* **[Various Simulation]: Benchmarking Robustness of 3D Object Detection to Common Corruptions in Autonomous Driving**                  
CVPR 2023                  
[[paper](https://arxiv.org/abs/2303.11040)] [[code](https://github.com/thu-ml/3D_Corruptions_AD)]  

* **[Snow Simulation]: LiDAR Point Cloud Translation Between Snow and Clear Conditions Using Depth Images and GANs**                  
IV 2023                  
[[paper](https://ieeexplore.ieee.org/abstract/document/10186814)]



* **[Various Simulation]: Robo3D: Towards Robust and Reliable 3D Perception against Corruptions**<br> <!-- id:5774feaa1608 -->
ICCV 2023                  
[[paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Kong_Robo3D_Towards_Robust_and_Reliable_3D_Perception_against_Corruptions_ICCV_2023_paper.pdf)] [[code](https://github.com/worldbench/Robo3D)]

* **[Snow Simulation]: L-DIG: A GAN-Based Method for LiDAR Point Cloud Processing under Snow Driving Conditions**                  
Sensors 2023                  
[[paper](https://www.mdpi.com/1424-8220/23/21/8660)]
### *2024*

* **[Snow Simulation]: LiDAR Point Cloud Augmentation for Adverse Conditions Using Conditional Generative Model**                  
Remote Sens. 2024                  
[[paper](https://www.mdpi.com/2072-4292/16/12/2247)]

* **[Rain Simulation]: Sunshine to Rainstorm: Cross-Weather Knowledge Distillation for Robust 3D Object Detection**                  
AAAI 2024                  
[[paper](https://arxiv.org/abs/2402.18493)] [[code](https://github.com/ylwhxht/SRKD-DRET)]  
### *2025*

* **[Snow Simulation]: Augmentation of LiDAR Scenes with Adverse Weather Conditions Using Latent Diffusion Models**<br> <!-- id:d6163f559d13 -->
ICONIP 2025<br>
[[paper](https://doi.org/10.1007/978-981-95-4097-6_14)] [[earlier preprint](https://arxiv.org/pdf/2501.01761)]

* **[Various Simulation]: WeatherGen: A Unified Diverse Weather Generator for LiDAR Point Clouds via Spider Mamba Diffusion**                  
CVPR 2025                  
[[paper](https://arxiv.org/abs/2504.13561)] [[code](https://github.com/wuyang98/weathergen)]

* **[Fog Simulation]: Simulation of LiDAR Under Fog with Generative Adversarial Networks for Robust 3D Object Detection**                  
International Journal of Automotive Technology 2025                  
[[paper](https://link.springer.com/article/10.1007/s12239-025-00319-4)]

* **[Rain Simulation]: LiDAR Light Scattering Augmentation (LISA): Physics-based Simulation of Adverse Weather Conditions for 3D Object Detection**<br> <!-- id:77aa8a468529 -->
ICASSP 2025<br>
[[paper](https://doi.org/10.1109/ICASSP49660.2025.10889253)] [[earlier preprint](https://arxiv.org/abs/2107.07004)] [[code](https://github.com/velatkilic/LISA)]

* **[Snow Simulation]: Towards Realistic LiDAR Intensity Simulation in Snowy Weather Using Physics-Informed Learning**<br> <!-- added:2026.12.28 -->
IEEE IV 2025<br>
[[paper](https://doi.org/10.1109/IV64158.2025.11097501)]

### *2026*

* **[Smoke Simulation]: Physically-Based LiDAR Smoke Simulation for Robust 3D Object Detection**                  
AAAI 2026                  
[[paper](https://ojs.aaai.org/index.php/AAAI/article/view/38348)]

* **[Various Simulation]: Simulating Realistic LiDAR Data Under Adverse Weather for Autonomous Vehicles: A Physics-Informed Learning Approach**                  
arXiv 2026 (preprint)<br>
[[paper](https://arxiv.org/abs/2604.01254)]

* **[Various Simulation]: OmniLiDAR: A Unified Diffusion Framework for Multi-Domain 3D LiDAR Generation**                  
arXiv 2026 (preprint)<br>
[[paper](https://arxiv.org/abs/2605.13815)]

* **Structure-to-Intensity Diffusion for Adverse-Weather LiDAR Generation**<br>
CVPR 2026<br>
[[paper](https://openaccess.thecvf.com/content/CVPR2026/html/Ni_Structure-to-Intensity_Diffusion_for_Adverse-Weather_LiDAR_Generation_CVPR_2026_paper.html)] [[DOI](https://doi.org/10.1109/CVPR54509.2026.03350)]

* **[Various Simulation]: ReaLiTy and LADS: A Unified Framework and Dataset Suite for LiDAR Adaptation Across Sensors and Adverse Weather Conditions**<br>
arXiv 2026 (preprint)<br>
[[paper](https://arxiv.org/abs/2604.10213)] [[project](https://voodooed.github.io/ReaLiTy/)] [[code](https://github.com/voodooed/ReaLiTy-Framework)]

* **[Snow Simulation]: From clear to snow: realistic LiDAR simulation via physical-statistical modeling**<br>
Expert Systems with Applications 2026<br>
[[paper](https://doi.org/10.1016/j.eswa.2026.132768)]

* **A Data Efficiency Study of Synthetic Fog for Object Detection Using the Clear2Fog Pipeline**<br>
Neurocomputing 2026; camera/LiDAR fog simulation, image-based detection study<br>
[[paper](https://doi.org/10.1016/j.neucom.2026.134798)] [[arXiv](https://arxiv.org/abs/2605.12608)] [[code](https://github.com/mmohamed28/Clear2Fog)]

* **Multi-Sensor Alignment for Weather Simulations**<br> <!-- id:c68f22c66463 -->
SPCOM 2026<br>
[[paper](https://doi.org/10.1109/SPCOM71105.2026.11622971)] [[arXiv](https://arxiv.org/abs/2607.25612)]

* **[Fog Simulation]: Fog-FWL: A Large-Scale Full-Waveform LiDAR Dataset for Recovering Fog-Hidden Objects**<br>
arXiv 2026 (preprint; data/simulator release announced)<br>
[[paper](https://arxiv.org/abs/2611.16742)]

* **[Various Simulation]: LiDAR Adverse-Weather Simulation with Ground Effect for Robust 3D Object Detection**<br>
Applied Sciences 2026<br>
[[paper](https://doi.org/10.3390/app16094409)] [[code](https://github.com/open-Simulation/LiDAR-snow-sim)]

* **Validated LiDAR Weather Models for Testing Automated Vehicles under Harsh Environmental Conditions**<br> <!-- added:2026.12.28 -->
IEEE Open Journal of Vehicular Technology 2026<br>
[[paper](https://doi.org/10.1109/OJVT.2026.3765867)]

* **[Snow Simulation]: Real LiDAR point cloud synthesis for 3D object detection in snowy weather**<br> <!-- added:2026.12.28 -->
Proceedings of the IMechE, Part D (first online 2025, volume year 2026)<br>
[[paper](https://doi.org/10.1177/09544070251332327)]

* **[Snow Simulation]: PhysBeam: Physics-Informed Beam Splatting for Snowy LiDAR Simulation**<br> <!-- added:2026.12.28 -->
BMVC 2026<br>
[[paper](https://doi.org/10.5244/C.40.136)] [[proceedings](https://bmvc2026.bmva.org/proceedings/papers/paper_00543/)]

* **[Rain Simulation]: Generating Rainy Scenarios With LiDAR for Autonomous Driving**<br> <!-- added:2026.12.28 -->
IEEE Robotics and Automation Letters 2026<br>
[[paper](https://doi.org/10.1109/LRA.2026.3664671)]

----
## <a id="lidarde"> LiDAR Denoiser<a href="#table-of-contents">🔝</a> 
### *2018*

 * **De-noising of lidar point clouds corrupted by snowfall**                  
CRV 2018                  
 [[paper](https://ieeexplore.ieee.org/abstract/document/8575761)]

### *2020*

 * **Fast and Accurate Desnowing Algorithm for LiDAR Point Clouds**                  
Access 2020                  
 [[paper](https://ieeexplore.ieee.org/abstract/document/9180326)]   

 * **CNN-based Lidar Point Cloud De-Noising in Adverse Weather**                  
RAL 2020                  
[[paper](https://arxiv.org/pdf/1912.03874)] [[code](https://github.com/rheinzler/PointCloudDeNoising)]   


### *2021*


 * **DSOR: A Scalable Statistical Filter for Removing Falling Snow from LiDAR Point Clouds in Severe Winter Weather**                  
arXiv 2021 (preprint)<br>
 [[paper](https://arxiv.org/abs/2109.07078)] [[code](https://bitbucket.org/autonomymtu/dsor_filter/src/master/)]





### *2022*

 * **De-snowing LiDAR Point Clouds With Intensity and Spatial-Temporal Features**                  
ICRA 2022                  
 [[paper](https://ieeexplore.ieee.org/document/9812241)]   

 * **A Scalable and Accurate De-Snowing Algorithm for LiDAR Point Clouds in Winter**                  
Remote Sens. 2022                  
 [[paper](https://www.mdpi.com/2072-4292/14/6/1468)]   
  * **Semantic Segmentation Based Rain and Fog Filtering Only by LiDAR Point Clouds**<br> <!-- id:ed876e4f6121 -->
ICUS 2022                  
 [[paper](https://ieeexplore.ieee.org/abstract/document/9986567)]

 * **LiSnowNet: Real-time Snow Removal for LiDAR Point Clouds**                  
IROS 2022                  
 [[paper](https://ieeexplore.ieee.org/abstract/document/9982248)] [[arXiv](https://arxiv.org/abs/2211.10023)] [[code](https://github.com/umautobots/lisnownet)]


 * **4DenoiseNet: Adverse Weather Denoising from Adjacent Point Clouds**<br> <!-- id:a29361f0a56c -->
IEEE Robotics and Automation Letters (Jan. 2023 issue), online 2022<br>
 [[paper](https://arxiv.org/abs/2209.07121)]  [[code](https://github.com/alvariseppanen/4DenoiseNet)] [[IEEE](https://ieeexplore.ieee.org/document/9976208)]


 * **Adaptive Two-Stage Filter for De-snowing LiDAR Point Clouds**                  
ICCRI 2022                  
 [[paper](https://doi.org/10.1109/ICCRI55461.2022.00013)]

### *2023*

 * **RGOR: De-noising of LiDAR point clouds with reflectance restoration in adverse weather**                  
ICTC. 2023                  
 [[paper](https://ieeexplore.ieee.org/abstract/document/10392388)]

 * **Denoising Point Clouds with Intensity and Spatial Features in Rainy Weather**                  
ICIP 2023                 
 [[paper](https://ieeexplore.ieee.org/abstract/document/10223164)]


* **GAN Inversion Based Point Clouds Denoising in Foggy Scenarios for Autonomous Driving**                  
ICDL 2023                  
[[paper](https://ieeexplore.ieee.org/abstract/document/10364496)]


### *2024*


 * **DCOR: Dynamic Channel-Wise Outlier Removal to De-Noise LiDAR Data Corrupted by Snow**                  
TITS 2024               
 [[paper](https://ieeexplore.ieee.org/abstract/document/10401021)]

 * **RGB-LiDAR sensor fusion for dust de-filtering in autonomous excavation applications**                  
Automation in Construction 2024                  
 [[paper](https://www.sciencedirect.com/science/article/pii/S0926580524005867#:~:text=In%20this%20article%2C%20a%20light%20detection%20and%20ranging,model%20was%20developed%20to%20filter%20airborne%20dust%20particles.)]

 * **An improved point cloud denoising method in adverse weather conditions based on PP-LiteSeg network**                  
PeerJ Computer Science 2024                  
 [[paper](https://peerj.com/articles/cs-1832.pdf)]

 * **Denoising Framework Based on Multiframe Continuous Point Clouds for Autonomous Driving LiDAR in Snowy Weather**<br> <!-- id:26b1c53ae0be -->
IEEE Sensors Journal 2024<br>
 [[paper](https://ieeexplore.ieee.org/abstract/document/10418150)] [[code](https://github.com/Naclzno/TOR)]

 * **Dust De-Filtering in LiDAR Applications With Conventional and CNN Filtering Methods**<br> <!-- id:c9aae64caced -->
IEEE Access 2024<br>
 [[paper](https://ieeexplore.ieee.org/abstract/document/10423020)]

 * **Label-Efficient Semantic Segmentation of LiDAR Point Clouds in Adverse Weather Conditions**<br> <!-- id:0dddbc94bd70 -->
IEEE Robotics and Automation Letters 2024<br>
 [[paper](https://ieeexplore.ieee.org/document/10517394)]

 * **AdWeatherNet: Adverse Weather Denoising with Point Cloud Spatiotemporal Attention**                  
VCIP 2024                  
 [[paper](https://ieeexplore.ieee.org/abstract/document/10849938)]

* **Self-supervised multi-echo point cloud denoising in snowfall**<br> <!-- id:f7d1b8500b1b -->
Pattern Recognition Letters 2024<br>
[[paper](https://doi.org/10.1016/j.patrec.2024.07.007)] [[arXiv](https://arxiv.org/abs/2305.14008)] [[code](https://github.com/alvariseppanen/SMEDen)]

* **3D-OutDet: A Fast and Memory Efficient Outlier Detector for 3D LiDAR Point Clouds in Adverse Weather**<br> <!-- added:2026.12.28 -->
IEEE IV 2024<br>
[[paper](https://doi.org/10.1109/IV55156.2024.10588582)] [[code](https://github.com/sporsho/3D_OutDet)] [[project](https://sporsho.github.io/3DOutDet)]

### *2025*


 * **AdverseNet: A LiDAR Point Cloud Denoising Network for Autonomous Driving in Rainy, Snowy, and Foggy Weather**<br> <!-- id:accc4be4e527 -->
IEEE Sensors Journal 2025<br>
 [[paper](https://ieeexplore.ieee.org/abstract/document/10832503)] [[code](https://github.com/Naclzno/AdverseNet)]

* **SCOPE: Spatial Context-Aware Pointcloud Encoder for Denoising Under the Adverse Weather Conditions**                  
Applied Sciences 2025                  
 [[paper](https://www.mdpi.com/2076-3417/15/18/10113)]

* **TADNet: A Time and Attention-Based Point Cloud Denoising Network for Autonomous Driving in Adverse Weather**                  
ISPRS Archives 2025                  
 [[paper](https://isprs-archives.copernicus.org/articles/XLVIII-G-2025/1733/2025/)]

* **TripleMixer: A Triple-Domain Mixing Model for Point Cloud Denoising Under Adverse Weather**<br> <!-- id:136ff553fb34 -->
IEEE Transactions on Image Processing 2025<br>
[[paper](https://doi.org/10.1109/TIP.2025.3629047)] [[arXiv](https://arxiv.org/abs/2408.13802)] [[code](https://github.com/Grandzxw/TripleMixer/)]

* **3D-UnOutDet: A Fast and Efficient Unsupervised Snow Removal Algorithm for 3D LiDAR Point Clouds**<br> <!-- id:d7a001047971 -->
IROS 2025<br>
[[paper](https://doi.org/10.1109/IROS60139.2025.11247379)] [[preprint](https://www.techrxiv.org/doi/full/10.36227/techrxiv.172865969.94242670)] [[code](https://github.com/sporsho/3DUnOutDet)] [[project](https://sporsho.github.io/3DUnOutDet)]

* **SnowSTNet: A Spatial-Temporal LiDAR Point Cloud Denoising Network for Autonomous Driving in Snowy Weather**<br> <!-- added:2026.12.28 -->
ISPRS Archives 2025<br>
[[paper](https://doi.org/10.5194/isprs-archives-XLVIII-G-2025-921-2025)]

* **A Rain Noise Removal Method for LiDAR Based on Comprehensive Confidence Score Decision**<br> <!-- added:2026.12.28 -->
IEEE Transactions on Instrumentation and Measurement 2025<br>
[[paper](https://doi.org/10.1109/TIM.2025.3602571)]

* **FedDeSnowNet: Federated De-snowing Network for LiDAR Point Clouds**<br> <!-- added:2026.12.28 -->
NPC 2024 (proceedings published 2025)<br>
[[paper](https://doi.org/10.1007/978-981-96-2864-3_12)]

### *2026*

* **IDSOR: Intensity- and Distance-Aware Statistical Outlier Removal for Weather-Robust LiDAR Point Clouds**                  
arXiv 2026 (preprint)<br>
 [[paper](https://arxiv.org/abs/2602.05876)]

* **A Lightweight Range-Image Network for LiDAR Point-Cloud Denoising in Adverse Weather**<br>
IEEE Access 2026<br>
 [[paper](https://doi.org/10.1109/ACCESS.2026.3659577)]

* **DeSnow-GNN: Spatiotemporal Graph Neural Network for Robust LiDAR Point Cloud Denoising in Adverse Weather**<br>
Advanced Engineering Informatics 2026<br>
 [[paper](https://doi.org/10.1016/j.aei.2026.104449)]

* **Weather-Robust LiDAR Perception: Point Cloud Restoration from Adverse Weather**                  
AAAI 2026                  
 [[paper](https://ojs.aaai.org/index.php/AAAI/article/view/37873)]

* **Adaptive Cross-Modal Denoising: Enhancing LiDAR-Camera Fusion Perception in Adverse Circumstances**                  
Sensors 2026                  
 [[paper](https://www.mdpi.com/1424-8220/26/2/408)]

* **Unsupervised Snowy-Weather Point Cloud Denoising via Two-Stage Filter-Network Collaboration**<br>
IEEE Transactions on Geoscience and Remote Sensing 2026<br>
[[paper](https://doi.org/10.1109/TGRS.2026.3687212)]

* **Spatially divided outlier removal for LiDAR de-noising in adverse weather conditions**<br>
Scientific Reports 2026<br>
[[paper](https://doi.org/10.1038/s41598-026-38674-6)]

* **LiDAR Point Cloud Denoising in Adverse Weather Based on Motion Compensation and Intensity-Aware Temporal Modeling**<br>
IDSAC 2026<br>
[[paper](https://doi.org/10.1109/IDSAC70973.2026.11650632)]

* **LiDAR Desnowing via Adaptive Snow-Candidate Generation and Confidence-Based Label Correction**<br>
IEEE Access 2026<br>
[[paper](https://doi.org/10.1109/ACCESS.2026.3663286)]

* **LIORNet: Self-Supervised LiDAR Snow Removal Framework for Autonomous Driving Under Adverse Weather Conditions**<br>
IEEE Transactions on Intelligent Transportation Systems 2026<br>
[[paper](https://doi.org/10.1109/TITS.2026.3746535)] [[arXiv](https://arxiv.org/abs/2603.19936)]

* **REHEARSE-3D: A Multi-Modal Emulated Rain Dataset for 3D Point Cloud De-Raining**<br>
Sensors 2026<br>
[[paper](https://doi.org/10.3390/s26020728)] [[project & data (real only)](https://sporsho.github.io/REHEARSE3D)]

* **LiDAR Point-Wise Segmentation-Based De-Noising for Autonomous Driving Perception System in Fog Weather**<br>
IEEE Access 2026<br>
[[paper](https://doi.org/10.1109/ACCESS.2026.3674455)]

* **Enhancing LiDAR Performance under Fog with Adaptive Multi-Echo and Feature-Based Filtering**<br> <!-- added:2026.12.28 -->
SAE Technical Paper 2026<br>
[[paper](https://doi.org/10.4271/2026-01-0011)]

* **3D-MMOutDet: 3D Multi-Modal Outlier Detector for Denoising Point Clouds in Adverse Weather**<br> <!-- added:2026.12.28 -->
IEEE Robotics and Automation Letters (February 2027 issue, DOI registered December 2026)<br>
[[paper](https://doi.org/10.1109/LRA.2026.3761274)] [[code](https://github.com/sporsho/3D_MMOutDet)]

* **A2CFlow: Range-Aware Rectified Flow for Efficient Adverse-Weather LiDAR Restoration**<br> <!-- added:2026.12.28 -->
IEEE Robotics and Automation Letters (February 2027 issue, DOI registered December 2026)<br>
[[paper](https://doi.org/10.1109/LRA.2026.3762839)] [[arXiv](https://arxiv.org/abs/2612.10841)] [[code](https://github.com/bonjour-npy/A2CFlow)]

* **A Parametric-Adaptive Filter for Improving LiDAR Performance Under Snowfall Conditions**<br> <!-- added:2026.12.28 -->
IEEE Transactions on Intelligent Transportation Systems 2026<br>
[[paper](https://doi.org/10.1109/TITS.2026.3665537)]

----




## <a id="lidar"> LiDAR/Camera-based Detector<a href="#table-of-contents">🔝</a>

### *2020*

* **1st Place Solution for Waymo Open Dataset Challenge - 3D Detection and Domain Adaptation**                  
arXiv 2020 (preprint)<br>
[[paper](https://arxiv.org/pdf/2006.15505)]  


### *2021*

* **SPG: Unsupervised Domain Adaptation for 3D Object Detection via Semantic Point Generation**                  
ICCV 2021<br>
[[paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Xu_SPG_Unsupervised_Domain_Adaptation_for_3D_Object_Detection_via_Semantic_ICCV_2021_paper.pdf)]  

* **3D Object Detection with SLS-Fusion Network in Foggy Weather Conditions**<br>
Sensors 2021<br>
[[paper](https://www.mdpi.com/1424-8220/21/20/6711)]
### *2022*

* **Rethinking LiDAR Object Detection in adverse weather conditions**                  
ICRA 2022                  
[[paper](https://ieeexplore.ieee.org/abstract/document/9812039)]  



* **LossDistillNet: 3D Object Detection in Point Cloud Under Harsh Weather Conditions**                  
 Access 2022                  
[[paper](https://doi.org/10.1109/ACCESS.2022.3197765)]

* **Robust 3D Object Detection in Cold Weather Conditions**                  
IV 2022                  
[[paper](https://ieeexplore.ieee.org/abstract/document/9827398)]  

* **Robust-FusionNet: Deep Multimodal Sensor Fusion for 3-D Object Detection Under Severe Weather Conditions**                  
 TIM 2022                  
[[paper](https://ieeexplore.ieee.org/abstract/document/9831988)]  

### *2023*

* **A Point Cloud-based 3D Object Detection Method for Winter Weather**                  
ISCER 2023                  
[[paper](https://ieeexplore.ieee.org/abstract/document/10266225)]



* **Source-free Unsupervised Domain Adaptation for 3D Object Detection in Adverse Weather**                  
ICRA 2023                  
[[paper](https://ieeexplore.ieee.org/abstract/document/10161341)] [[code](https://github.com/deeptibhegde/UncertaintyAwareMeanTeacher)]  


* **Enhancing Lidar-based Object Detection in Adverse Weather using Offset Sequences in Time**                  
ICECET 2023                  
[[paper](https://arxiv.org/pdf/2401.09049)]

* **Towards Robust 3D Object Detection In Rainy Conditions**<br>
ITSC 2023<br>
[[paper](https://arxiv.org/abs/2310.00944)] [[DOI](https://doi.org/10.1109/ITSC57777.2023.10422250)]

### *2024*

 * **Geometric information constraint 3D object detection from LiDAR point cloud for autonomous vehicles under adverse weather**                  
Transportation research part C: emerging technologies 2024                  
[[paper](https://www.sciencedirect.com/science/article/pii/S0968090X24000767)]   

* **Sunshine to Rainstorm: Cross-Weather Knowledge Distillation for Robust 3D Object Detection**                  
AAAI 2024                  
[[paper](https://arxiv.org/abs/2402.18493)] [[code](https://github.com/ylwhxht/SRKD-DRET)]  

* **SAMFusion: Sensor-Adaptive Multimodal Fusion for 3D Object Detection in Adverse Weather**                  
ECCV 2024                  
[[paper](https://link.springer.com/chapter/10.1007/978-3-031-73030-6_27)]  [[project](https://light.princeton.edu/publication/samfusion/)] [[code](https://github.com/torc-ai/SamFusion)]

* **An Adaptive Multimodal Fusion 3D Object Detection Algorithm for Unmanned Systems in Adverse Weather**<br>
Electronics 2024<br>
[[paper](https://www.mdpi.com/2079-9292/13/23/4706)]



* **LiDAR Point Cloud Augmentation for Adverse Conditions Using Conditional Generative Model**                  
Remote Sensing 2024                  
[[paper](https://www.mdpi.com/2072-4292/16/12/2247)]

* **MonoWAD: Weather-Adaptive Diffusion Model for Robust Monocular 3D Object Detection**<br>
ECCV 2024; monocular<br>
[[paper](https://arxiv.org/abs/2407.16448)] [[code](https://github.com/VisualAIKHU/MonoWAD)]

### *2025*

* **AWARDistill: Adaptive and robust 3D object detection in adverse conditions through knowledge distillation**,Expert Systems with Applications                  
2025                  
[[paper](https://www.sciencedirect.com/science/article/abs/pii/S0957417424028999)] 


* **3D vision object detection for autonomous driving in fog using LiDaR**                  
Simulation Modelling Practice and Theory 2025                  
[[paper](https://www.sciencedirect.com/science/article/abs/pii/S1569190X25000243)]


* **Equirectangular Point Reconstruction for Domain Adaptive Multimodal 3D Object Detection in Adverse Weather Conditions**                  
AAAI 2025                  
[[paper](https://ojs.aaai.org/index.php/AAAI/article/view/33035)] [[code](https://github.com/jhyoon964/EquiDetect)]

* **WCGNet: A Weather Codebook and Gating Fusion for Robust 3D Detection Under Adverse Conditions**                  
Electronics 2025                  
[[paper](https://www.mdpi.com/2079-9292/14/22/4379)]

* **AWAD-Fusion: Dynamic Multi-sensor Fusion Framework for Robust 3D Object Detection in Adverse Weather**                  
ICIC 2025                  
[[paper](https://link.springer.com/chapter/10.1007/978-981-96-9794-6_12)]

* **MOS: Model Synergy for Test-Time Adaptation on LiDAR-Based 3D Object Detection**                  
ICLR 2025                  
[[paper](https://arxiv.org/abs/2406.14878)] [[code](https://github.com/zhuoxiao-chen/MOS)]

* **[MoME]: Resilient Sensor Fusion Under Adverse Sensor Failures via Multi-Modal Expert Fusion**<br>
CVPR 2025<br>
[[paper](https://openaccess.thecvf.com/content/CVPR2025/html/Park_Resilient_Sensor_Fusion_Under_Adverse_Sensor_Failures_via_Multi-Modal_Expert_CVPR_2025_paper.html)] [[code](https://github.com/konyul/MoME)]

* **Improving Weather-based OOD Generalisation in Lidar-based Object Detection Models via Adversarial Training**<br>
CVPR Workshops (SAIAD) 2025<br>
[[paper](https://openaccess.thecvf.com/content/CVPR2025W/SAIAD/html/Batten_Improving_Weather-based_OOD_Generalisation_in_Lidar-based_Object_Detection_Models_via_CVPRW_2025_paper.html)]

* **BEVFog: Enhancing Vision-Based Roadside 3D Object Detection Robustness Under Foggy Conditions**<br>
ECAI 2025; roadside camera-based<br>
[[paper](https://doi.org/10.3233/FAIA251235)]

* **Enhanced Snow Weather 3D Object Detection with Data Augmentation and Multi-stage Coarse-to-fine Regression**<br>
ICICSP 2025<br>
[[paper](https://doi.org/10.1109/ICICSP66564.2025.11338452)]

* **Robust Object Detection Under Snowfall Weather Condition from LiDAR Point Cloud**<br> <!-- added:2026.12.28 -->
NNICE 2025<br>
[[paper](https://doi.org/10.1109/NNICE64954.2025.11064309)]

* **3D vehicle detection improving method fusing image and LiDAR in foggy environment**<br> <!-- added:2026.12.28 -->
Journal of Highway and Transportation Research and Development (English Edition) 2025<br>
[[paper](https://doi.org/10.26599/HTRD.2025.9480083)]

### *2026*

* **[SeBFusion]: Semantic-Enhanced Bidirectional Multimodal Fusion for 3D Object Detection Under Adverse Weather**<br> <!-- id:2df0dc0d4db0 -->
Applied Sciences 2026                  
[[paper](https://www.mdpi.com/2076-3417/16/6/2943)]

* **Robust multimodal 3D object detection: overcoming weather challenges in autonomous driving perception systems**                  
Signal, Image and Video Processing 2026                  
[[paper](https://link.springer.com/article/10.1007/s11760-025-05081-9)]

* **Unified Auxiliary Restoration Network for Robust Multimodal 3D Object Detection in Adverse Conditions**                  
Neural Networks 2026                  
[[paper](https://www.sciencedirect.com/science/article/pii/S0893608025008731)] [[code](https://github.com/jhyoon964/auxphere)]

* **RobusTor3D: Robust Multimodal 3D Object Detector for Autonomous Driving by Vision-Language Knowledge Blending**                  
AAAI 2026                  
[[paper](https://ojs.aaai.org/index.php/AAAI/article/view/38163)]

* **Focal Density-Aware Fusion: A Robust LiDAR-Camera 3D Object Detection Framework for Intelligent Environmental Sanitation in Adverse Weather Conditions**                  
Digital Signal Processing 2026                  
[[paper](https://www.sciencedirect.com/science/article/pii/S1051200426003593)]

* **Diffusion-Based Restoration for Multi-Modal 3D Object Detection in Adverse Weather**<br>
IEEE Robotics and Automation Letters 2026<br>
[[paper](https://doi.org/10.1109/LRA.2026.3692085)] [[arXiv](https://arxiv.org/abs/2512.13107)] [[project (code pending)](https://github.com/SCNU-RILAB/DiffFusion)]

* **UniDA3D: A Unified Domain-Adaptive Framework for Multi-View 3D Object Detection**<br>
arXiv 2026 (preprint; camera-based)<br>
[[paper](https://arxiv.org/abs/2603.27995)]

* **RayD3D: Distilling Depth Knowledge Along the Ray for Robust Multi-View 3D Object Detection**<br> <!-- id:035a029c0ccb -->
AAAI 2026 (camera-based)<br>
[[paper](https://doi.org/10.1609/aaai.v40i5.37359)] [[arXiv](https://arxiv.org/abs/2603.07493)]

* **Post Fusion Bird's Eye View Feature Stabilization for Robust Multimodal 3D Detection**<br>
IROS 2026<br>
[[paper](https://doi.org/10.1109/IROS61738.2026.11777114)] [[arXiv](https://arxiv.org/abs/2603.05623)]

* **PASENet: Snowy Scene 3D Object Detection With Pillar-Wise Attention and Semantic Enhancement**<br>
IET Image Processing (first online 2025; volume year 2026)<br>
[[paper](https://doi.org/10.1049/ipr2.70257)]

* **PhD-DETR: Physics-guided depth-aware transformer for monocular 3D object detection under adverse weather conditions**<br>
Applied Soft Computing 2026; monocular<br>
[[paper](https://doi.org/10.1016/j.asoc.2026.116147)]

* **ResiDet: Robust point cloud object detection framework under degraded visual environments with state space model**<br>
Pattern Recognition 2026<br>
[[paper](https://doi.org/10.1016/j.patcog.2026.114477)]

* **WILD SAM: A Simulated-and-Real Data Augmentation for Autonomous Driving Perception under Challenging Weather**<br>
IEEE IV 2026<br>
[[paper](https://doi.org/10.1109/IV66570.2026.11624027)] [[arXiv](https://arxiv.org/abs/2605.01081)] [[code](https://github.com/Kh-Hamed/WILD-SAM)]

* **Physically Interpretable Object Detection in Foggy Point Cloud**<br>
IEEE Transactions on Multimedia 2026<br>
[[paper](https://doi.org/10.1109/TMM.2026.3729394)]

* **FogFusion: Robust 3D object detection based on camera-LiDAR fusion for autonomous driving in foggy weather conditions**<br>
Proceedings of the IMechE, Part D (first online 2025; volume year 2026)<br>
[[paper](https://doi.org/10.1177/09544070251327229)]

* **MonoEM: Object-level Monocular 3D Object Detection Based on Equirectangular Map under Inclement Weather**<br>
ICRA 2026; monocular<br>
[[paper](https://doi.org/10.1109/ICRA57385.2026.11697149)] [[code](https://github.com/yeonwoo29/MonoEM)]

* **MonoRange: Monocular 3-D Object Detection Based on Object-Centric Range Map in Adverse Weather Conditions**<br>
IEEE TITS 2026; monocular<br>
[[paper](https://doi.org/10.1109/TITS.2026.3652840)]

* **WeatherFusion: Weather-Robust LiDAR-Camera 3D Object Detection via Multimodal Adverse-Weather Simulation and Reliability-Aware Fusion**<br>
Image and Graphics (LNCS) 2026<br>
[[paper](https://doi.org/10.1007/978-981-92-7192-4_29)]

* **RASR-SASD3D: A Region-Adaptive Structure Recovery and Spatial-Adaptive Structure Distillation Method for LiDAR-Based 3D Object Detection in Rainy Weather**<br>
Sensors 2026<br>
[[paper](https://doi.org/10.3390/s26227223)]

----
## <a id="radar"> Radar Detection and Fusion <a href="#table-of-contents">🔝</a>
### *2022*

* **K-Radar: 4D Radar Object Detection for Autonomous Driving in Various Weather Conditions**<br>
NeurIPS 2022<br>
[[paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/185fdf627eaae2abab36205dcd19b817-Paper-Datasets_and_Benchmarks.pdf)] [[code&data](https://github.com/kaist-avelab/K-Radar)]  
### *2024*

* **TL-4DRCF: A Two-Level 4-D Radar–Camera Fusion Method for Object Detection in Adverse Weather**<br> <!-- id:af87bd7d96c6 -->
IEEE Sensors Journal 2024<br>
[[paper](https://ieeexplore.ieee.org/document/10491101)]

### *2025*

* **RobuRCDet: Enhancing Robustness of Radar-Camera Fusion in Bird's Eye View for 3D Object Detection**<br> <!-- id:1ad4c87efad4 -->
ICLR 2025<br>
[[paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/21dabaacda3edba8bb281da45d7cbc17-Paper-Conference.pdf)] [[arXiv](https://arxiv.org/abs/2502.13071)]

* **Wavelet-based Multi-View Fusion of 4D Radar Tensor and Camera for Robust 3D Object Detection**                  
arXiv 2025 (preprint)<br>
[[paper](https://arxiv.org/abs/2512.22972)]

* **Proposal for an Object Detection Method Using Multiple 4D Radars in Snowy Environment**<br> <!-- added:2026.12.28 -->
IEEE RadarConf 2025<br>
[[paper](https://doi.org/10.1109/RadarConf2559087.2025.11205128)]

* **Leveraging TS2Vec to Enhance Radar-Based Object Detection Under Adverse Weather Conditions**<br> <!-- added:2026.12.28 -->
IEEE SENSORS 2025<br>
[[paper](https://doi.org/10.1109/SENSORS59705.2025.11330353)]

### *2026*

* **Robust BEV Perception via Dual 4D Radar–Camera Fusion Under Adverse Conditions with Fog-Aware Enhancement**                  
Electronics 2026                  
[[paper](https://www.mdpi.com/2079-9292/15/6/1284)]

* **DinoRADE: Full Spectral Radar-Camera Fusion with Vision Foundation Model Features for Multi-class Object Detection in Adverse Weather**<br>
CVPR Workshops (DriveX) 2026<br>
[[paper](https://openaccess.thecvf.com/content/CVPR2026W/DriveX/papers/Leitgeb_DinoRADE_Full_Spectral_Radar-Camera_Fusion_with_Vision_Foundation_Model_Features_CVPRW_2026_paper.pdf)] [[arXiv](https://arxiv.org/abs/2604.08074)] [[code](https://github.com/chr-is-tof/RADE-Net)]

* **HyperDet: 3D Object Detection with Hyper 4D Radar Point Clouds**<br>
arXiv 2026 (preprint)<br>
[[paper](https://arxiv.org/abs/2602.11554)]

* **Bridging the performance gap of 3D object detection in adverse weather conditions via camera-radar distillation (ChinaMM)**<br>
Displays 2026<br>
[[paper](https://www.sciencedirect.com/science/article/pii/S0141938225003579)]

* **RadarXFormer: Robust Object Detection via Cross-Dimension Fusion of 4D Radar Spectra and Images for Autonomous Driving**<br>
arXiv 2026 (preprint)<br>
[[paper](https://arxiv.org/abs/2603.14822)] [[code](https://github.com/YueSun0609/RadarXFormer)]

* **MLF-4DRCNet: Multi-Level Fusion with 4D Radar and Camera for 3D Object Detection in Autonomous Driving**<br>
Information Fusion 2026<br>
[[paper](https://doi.org/10.1016/j.inffus.2026.104377)] [[arXiv](https://arxiv.org/abs/2509.18613)]

* **RADE-Net: Robust Attention Network for Radar-Only Object Detection in Adverse Weather**<br>
IEEE IV 2026<br>
[[paper](https://doi.org/10.1109/IV66570.2026.11624071)] [[arXiv](https://arxiv.org/abs/2602.19994)] [[code](https://github.com/chr-is-tof/RADE-Net)]

* **STAR: Scene- and Task-Aware 4D Radar Preprocessing Towards End-to-End Cognitive Radar**<br>
arXiv 2026 (preprint)<br>
[[paper](https://arxiv.org/abs/2609.24151)]

* **SRF: Stereo-Radar Fusion for 3D Object Detection in Adverse Weather Conditions**<br>
IEEE IV 2026<br>
[[paper](https://doi.org/10.1109/IV66570.2026.11624060)]

* **[RFusion4D]: Robust Fusion of 4-D Radar and Camera for All-Weather Perception in Autonomous Driving**<br>
IEEE Open Journal of Intelligent Transportation Systems 2026<br>
[[paper](https://doi.org/10.1109/OJITS.2026.3706683)]

* **DISADet: Depth interaction and semantic alignment for 4D radar–camera 3D object detection**<br>
Displays (volume year 2027; available online 2026)<br>
[[paper](https://doi.org/10.1016/j.displa.2026.103666)]

* **[4DRAIN]: K-Radar+: 4D Radar Raw ADC Dataset and Array-Informed Network for Autonomous Driving**<br> <!-- added:2026.12.28 -->
arXiv 2026 (preprint, data and code announced)<br>
[[paper](https://arxiv.org/abs/2612.25174)]

* **Leveraging contrastive predictive coding to enhance radar-based object detection under adverse weather conditions**<br> <!-- added:2026.12.28 -->
Journal of the Franklin Institute 2026<br>
[[paper](https://doi.org/10.1016/j.jfranklin.2026.109084)]

----
## <a id="l3r"> LiDAR and Radar Fusion (Including Scanning Radar)<a href="#table-of-contents">🔝</a>
### *2020*

 * **Seeing Through Fog Without Seeing Fog: Deep Multimodal Sensor Fusion in Unseen Adverse Weather**                  
CVPR 2020                  
[[paper](https://arxiv.org/abs/1902.08913)] [[evaluation tools](https://github.com/princeton-computational-imaging/SeeingThroughFog)]
### *2021*

* **Robust Multimodal Vehicle Detection in Foggy Weather Using Complementary Lidar and Radar Signals**                  
CVPR 2021                  
[[paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Qian_Robust_Multimodal_Vehicle_Detection_in_Foggy_Weather_Using_Complementary_Lidar_CVPR_2021_paper.pdf)] [[code](https://github.com/qiank10/MVDNet)]  
### *2022*

* **Modality-Agnostic Learning for Radar-Lidar Fusion in Vehicle Detection**                  
CVPR 2022                  
[[paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Li_Modality-Agnostic_Learning_for_Radar-Lidar_Fusion_in_Vehicle_Detection_CVPR_2022_paper.pdf)]

### *2023*

* **ST-MVDNET++: IMPROVE VEHICLE DETECTION WITH LIDAR-RADAR GEOMETRICAL AUGMENTATION VIA SELF-TRAINING**                  
ICASSP 2023                  
[[paper](https://ieeexplore.ieee.org/abstract/document/10096041)]  [[MVDNet baseline](https://github.com/qiank10/MVDNet)]

* **Bi-LRFusion: Bi-Directional LiDAR-Radar Fusion for 3D Dynamic Object Detection**                  
CVPR 2023                  
[[paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Wang_Bi-LRFusion_Bi-Directional_LiDAR-Radar_Fusion_for_3D_Dynamic_Object_Detection_CVPR_2023_paper.pdf)] 
### *2024*

 * **3D Object Detection Algorithm in Adverse Weather Conditions Based on LiDAR-Radar Fusion**                  
CCC 2024                  
[[paper](https://ieeexplore.ieee.org/abstract/document/10661603)] 



* **RaLiBEV: Radar and LiDAR BEV Fusion Learning for Anchor Box Free Object Detection Systems**<br> <!-- id:09356c2bc4ea -->
IEEE Transactions on Circuits and Systems for Video Technology (vol. 35, 2025), online 2024<br>
[[paper](https://arxiv.org/abs/2211.06108#:~:text=In%20this%20paper%2C%20we%20propose%20a%20bird%27s-eye%20view,radar%20range-azimuth%20heatmap%20and%20the%20LiDAR%20point%20c)]  [[code](https://github.com/yyxr75/RaLiBEV)]

* **SAMFusion: Sensor-Adaptive Multimodal Fusion for 3D Object Detection in Adverse Weather**                  
ECCV 2024                  
[[paper](https://link.springer.com/chapter/10.1007/978-3-031-73030-6_27)]  [[project](https://light.princeton.edu/publication/samfusion/)] [[code](https://github.com/torc-ai/SamFusion)]

* **TransFusion: Multi-Modal Robust Fusion for 3D Object Detection in Foggy Weather Based on Spatial Vision Transformer**                  
TITS 2024                  
[[paper](https://ieeexplore.ieee.org/abstract/document/10591357)]

* **3D Detection Under Foggy Weather: The Effective Multi-Sensor Fusion of LiDAR and Radar**<br>
IEEE SECON 2024<br>
[[paper](https://doi.org/10.1109/SECON64284.2024.10934948)]

### *2026*

* **MVDFusion: Multimodal Vehicle Detection in Foggy Weather Using LiDAR and Radar Fusion**                  
Sensors 2026                  
[[paper](https://www.mdpi.com/1424-8220/26/9/2663)]

* **SWG-Fusion: Soft weather-guided multimodal fusion with VLM-assistance for BEV object detection under harsh weather**<br>
Pattern Recognition 2026 (BEV detection on RADIATE)<br>
[[paper](https://doi.org/10.1016/j.patcog.2026.113398)]

* **SF-MVD: Sensor Failure-Aware Multi-Modal Vehicle Detection with Lidar-Radar Fusion in Foggy Weather**<br> <!-- added:2026.12.28 -->
ICASSP 2026 (vehicle detection on Oxford Radar RobotCar)<br>
[[paper](https://doi.org/10.1109/ICASSP55912.2026.11460759)]

----
## <a id="l4r"> LiDAR and 4D Radar Fusion<a href="#table-of-contents">🔝</a>


### *2024*


* **Towards Robust 3D Object Detection with LiDAR and 4D Radar Fusion in Various Weather Conditions**                  
CVPR 2024                  
[[paper](https://openaccess.thecvf.com/content/CVPR2024/html/Chae_Towards_Robust_3D_Object_Detection_with_LiDAR_and_4D_Radar_CVPR_2024_paper.html)] [[code](https://github.com/yujeong-star/RL_3DOD)]  

* **RLNet: Adaptive Fusion of 4D Radar and Lidar for 3D Object Detection**<br>
ECCV 2024 Workshop<br>
[[paper](https://openreview.net/forum?id=I5IIhtSbMe)]

 * **LiDAR-based All-weather 3D Object Detection via Prompting and Distilling 4D Radar**                  
ECCV 2024                  
[[paper](https://link.springer.com/chapter/10.1007/978-3-031-72992-8_21)] [[code](https://github.com/yujeong-star/LOD_PDR)]  
### *2025*

* **L4DR: LiDAR-4DRadar Fusion for Weather-Robust 3D Object Detection**                  
AAAI 2025                  
[[paper](https://arxiv.org/pdf/2408.03677)] [[code](https://github.com/ylwhxht/L4DR)]  

* **MoRAL: Motion-aware Multi-Frame 4D Radar and LiDAR Fusion for Robust 3D Object Detection**<br>
ITSC 2025<br>
[[paper](https://doi.org/10.1109/ITSC60802.2025.11423633)] [[arXiv](https://arxiv.org/abs/2505.09422)]

* **Availability-aware Sensor Fusion via Unified Canonical Space**<br>
NeurIPS 2025<br>
[[paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/80bd5c815cdb033ac23eb27605adaaba-Abstract-Conference.html)] [[arXiv](https://arxiv.org/abs/2503.07029)] [[code](https://github.com/kaist-avelab/K-Radar/blob/main/docs/sensor_fusion.md)]

* **DLRFusion: Doppler-Aware LiDAR-RADAR Fusion for Weather-Robust 3D Detection**                  
ICCV 2025                  
[[paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Chae_Doppler-Aware_LiDAR-RADAR_Fusion_for_Weather-Robust_3D_Detection_ICCV_2025_paper.pdf)]

* **DA3D: Domain-Aware Dynamic Adaptation for All-Weather Multimodal 3D Detection**<br> <!-- added:2026.12.28 -->
ACM Multimedia 2025<br>
[[paper](https://doi.org/10.1145/3746027.3755708)] [[code](https://github.com/Dawns14/DA3D)]

### *2026*

* **AW-MoE: All-Weather Mixture of Experts for Robust Multi-Modal 3D Object Detection**<br>
arXiv 2026 (preprint)<br>
[[paper](https://arxiv.org/abs/2603.16261)] [[project (code pending)](https://github.com/windlinsherlock/AW-MoE)]

* **Beyond pillars: Advancing 3D object detection with salient voxel enhancement of LiDAR-4D radar fusion**<br>
Pattern Recognition 2026<br>
[[paper](https://www.sciencedirect.com/science/article/pii/S0031320325015043)] [[code](https://github.com/icdm-adteam/SVEFusion)]

* **[REL]: Towards Accurate 3D Object Detection in Adverse Weather by Leveraging 4D Radar for LiDAR Geometry Enhancement**<br> <!-- id:f89ec1009715 -->
AAAI 2026                  
[[paper](https://ojs.aaai.org/index.php/AAAI/article/view/37916)]

* **Weather-Conditioned Branch Routing for Robust LiDAR-Radar 3D Object Detection**                  
arXiv 2026 (preprint)<br>
[[paper](https://arxiv.org/abs/2604.05405)]

* **FusionBev: LiDAR and 4D Radar Fusion for 3D Object Detection**                  
Information Fusion 2026                  
[[paper](https://www.sciencedirect.com/science/article/pii/S1566253526001193)]

* **RAF: Reliability-Aware Fusion of Camera, LiDAR, and 4D RADAR for Robust 3D Object Detection in Adverse Weather**<br>
ECCV 2026<br>
[[paper](https://doi.org/10.1007/978-3-032-37517-9_12)] [[arXiv](https://arxiv.org/abs/2607.04587)] [[code](https://github.com/parkie0517/RAF)]

* **A 4D radar and LiDAR fusion framework for weather-robust 3D object detection**<br>
Neural Networks (volume year 2027; available online 2026)<br>
[[paper](https://doi.org/10.1016/j.neunet.2026.109439)]

* **Open-Weather Robust 3D Detection via Dual-Critic Diffusion Alignment**<br>
ECCV 2026<br>
[[paper](https://doi.org/10.1007/978-3-032-37435-6_22)] [[arXiv](https://arxiv.org/abs/2607.01983)] [[project (code pending)](https://github.com/Mangonn/DCDA)]

* **ATN3D: Density-Aware LiDAR-Radar Early 3-D Object Detection Under Extreme Sparsity**<br> <!-- id:e74eca49de84 -->
IEEE Transactions on Intelligent Transportation Systems 2026<br>
[[paper](https://doi.org/10.1109/TITS.2026.3760710)] [[arXiv](https://arxiv.org/abs/2606.09634)]

* **HVA-Fusion: Hierarchical Velocity-Aware 4D Radar-LiDAR Fusion for Robust 3D Object Detection**<br>
ECCV 2026<br>
[[paper](https://doi.org/10.1007/978-3-032-37419-6_18)]

* **[LiRaDE]: Improving Adverse Weather Detection through Radar-Centric Early Fusion with Lidar Features**<br>
EuRAD 2026<br>
[[paper](https://doi.org/10.23919/EuRAD69232.2026.11747683)] [[related RADE-Net repository](https://github.com/chr-is-tof/RADE-Net)]

* **KROMA: Knowledge-Retaining Online Multimodal Adaptation for 3D Object Detection in Changing Driving Conditions**<br>
arXiv 2026 (preprint)<br>
[[paper](https://arxiv.org/abs/2611.37227)]

* **[R-DTFA]: Trustworthy open-weather 3D detection via Radar-Guided Dynamic Target Feature Alignment**<br> <!-- added:2026.12.28 -->
Computers and Electrical Engineering 2026<br>
[[paper](https://doi.org/10.1016/j.compeleceng.2026.111581)]

* **LiRA-Merge: Online Model Merging for Test-Time Modality Rebalancing in LiDAR-RADAR 3D Detection**<br> <!-- added:2026.12.28 -->
AAAI 2027 (accepted, author-reported) · arXiv 2026<br>
[[paper](https://arxiv.org/abs/2612.21097)] [[project (code pending)](https://github.com/wooseong97/LiRA-Merge)]

----
## <a id="icp"> with Cooperative Perception <a href="#table-of-contents">🔝</a> 
### *2024*

* **Weather-Aware Collaborative Perception With Uncertainty Reduction**<br>
TITS 2024                  
[[paper](https://ieeexplore.ieee.org/document/10739668)]
### *2025*

 * **V2X-R: Cooperative LiDAR-4D Radar Fusion with Denoising Diffusion for 3D Object Detection**<br>
CVPR 2025                  
[[paper](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_V2X-R_Cooperative_LiDAR-4D_Radar_Fusion_with_Denoising_Diffusion_for_3D_CVPR_2025_paper.html)] [[code&data](https://github.com/ylwhxht/V2X-R)]

* **CoInfra: A Large-Scale Cooperative Infrastructure Perception System and Dataset for Vehicle-Infrastructure Cooperation in Adverse Weather**                  
arXiv 2025 (preprint)<br>
[[paper](https://arxiv.org/abs/2507.02245)] [[code&data](https://github.com/NingMingHao/CoInfra)] [[data](https://huggingface.co/datasets/MinghaoNing/CoInfra)]

* **Adver-City: Open-Source Multi-Modal Dataset for Collaborative Perception Under Adverse Weather Conditions**<br>
ITSC 2025<br>
[[paper](https://doi.org/10.1109/ITSC60802.2025.11423805)] [[arXiv](https://arxiv.org/abs/2410.06380)] [[code & data](https://github.com/QUARRG/Adver-City)] [[project](https://labs.cs.queensu.ca/quarrg/datasets/adver-city/)]

* **V2X-Radar: A Multi-modal Dataset with 4D Radar for Cooperative Perception**<br>
NeurIPS 2025 (Spotlight)<br>
[[paper](https://arxiv.org/abs/2411.10962)] [[code & data](https://github.com/yanglei18/V2X-Radar)] [[proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a501f3238029713afdad57ce7924667a-Abstract-Datasets_and_Benchmarks_Track.html)] [[data](https://huggingface.co/datasets/yanglei18/V2X-Radar)]

* **V2X-DGW: Domain Generalization for Multi-Agent Perception Under Adverse Weather Conditions**<br> <!-- id:d00590d3cd5d -->
ICRA 2025<br>
[[paper](https://doi.org/10.1109/ICRA55743.2025.11127945)] [[arXiv](https://arxiv.org/html/2403.11371)] [[code](https://github.com/Baolu1998/V2X-DGW)]

### *2026*

* **4-D Radar Meets LiDAR and Camera: Cooperative Perception under Adverse Weather**<br>
CVPR Workshops (DriveX) 2026<br>
[[paper](https://openaccess.thecvf.com/content/CVPR2026W/DriveX/html/Yazgan_4-D_Radar_Meets_LiDAR_and_Camera_Cooperative_Perception_under_Adverse_CVPRW_2026_paper.html)] [[data & simulation tools](https://github.com/fzi-forschungszentrum-informatik/SlimComm)]

* **DenoiseCP-Net: Efficient Collective Perception in Adverse Weather via Joint LiDAR-Based 3D Object Detection and Denoising**<br>
IEEE IV 2026<br>
[[paper](https://doi.org/10.1109/IV66570.2026.11623834)] [[arXiv](https://arxiv.org/abs/2507.06976)]

* **Hybrid Robust Collaborative Perception with LiDAR-4D Radar Fusion under Adverse Weather Conditions**<br>
CVPR 2026<br>
[[paper](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Hybrid_Robust_Collaborative_Perception_with_LiDAR-4D_Radar_Fusion_under_Adverse_CVPR_2026_paper.html)] [[DOI](https://doi.org/10.1109/CVPR54509.2026.02261)]

* **SV2V-RSim: A Comprehensive Benchmark for Self-Selective V2V Cooperative Perception with Near-Realistic Data**<br>
arXiv 2026 (preprint, training data available, evaluation code pending)<br>
[[paper](https://arxiv.org/abs/2609.32863)] [[data (training only)](https://huggingface.co/datasets/RainyWu/SV2V-RSim)]

* **Toward Robust Collaborative Perception under Adverse Weather Conditions via Dual-branch Network**<br>
ICRA 2026<br>
[[paper](https://doi.org/10.1109/ICRA57385.2026.11696280)]

* **[HeightFusion++]: Towards Roadside Multi-modal Fusion under Challenging Weather: A Large-scale Real-World Dataset and Robust Cooperative Perception Method**<br>
Scientific Data 2026<br>
[[paper](https://doi.org/10.1038/s41597-026-08810-y)] [[data (intersections)](https://doi.org/10.6084/m9.figshare.34554918)] [[data (road)](https://doi.org/10.6084/m9.figshare.34556145)]

* **CoReQ: Condition-Aware Cross-Modal Repair and Quality-Guided Robust Collaborative Perception**<br>
arXiv 2026 (preprint)<br>
[[paper](https://arxiv.org/abs/2611.32588)]

* **Understanding and Repairing Cooperative Perception under Adverse Weather**<br>
arXiv 2026 (preprint)<br>
[[paper](https://arxiv.org/abs/2610.35110)]
