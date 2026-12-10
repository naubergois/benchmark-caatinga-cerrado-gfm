# Referencias verificadas na web (10/12/2026)

Cada item abaixo foi encontrado e conferido em busca web nesta data (titulo + DOI/URL). Nada aqui veio so da memoria de um modelo.

## Modelos de fundacao e area queimada
- Szwarcman et al. Prithvi-EO-2.0: A Versatile Multi-Temporal Foundation Model for Earth Observation Applications. arXiv:2412.02732. https://arxiv.org/abs/2412.02732
- Modelo Prithvi-EO-2.0-300M-BurnScars (HLS Burn Scars, ~800 chips dos EUA; IoU queimado 87,52 no teste). https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars
- Prithvi-EO-1.0-100M-burn-scar (IoU 0,73). https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-1.0-100M-burn-scar
- Jakubik et al. TerraMind: Large-Scale Generative Multimodality for Earth Observation. ICCV 2025. arXiv:2504.11171. https://arxiv.org/abs/2504.11171
- TerraMind-base-Fire (S2L2A + S1RTC + DEM, 4 datas, ajustado no ImpactMesh-Fire). https://huggingface.co/ibm-esa-geospatial/TerraMind-base-Fire
- ImpactMesh-Fire (IBM/DLR/ESA; S1+S2+DEM, 229 eventos, rotulos Copernicus EMS, CC-BY 4.0; split test_holdout por evento). https://huggingface.co/datasets/ibm-esa-geospatial/ImpactMesh-Fire ; https://github.com/IBM/ImpactMesh ; blog IBM 25/11/2025: https://research.ibm.com/blog/geospatial-flood-and-wildfire-mapping
- Low-Rank Adaptation of Geospatial Foundation Models for Wildfire Mapping Using Sentinel-2 Data. arXiv:2605.04989 (TerraMind, DINOv3, Prithvi-v2; 3.820 incendios EUA e Canada, 2017-2023; LoRA generaliza melhor). https://arxiv.org/abs/2605.04989
- Gonzalez-Calabuig, Cohrs, Nedungadi et al. SHRUG-FM: Reliability-Aware Foundation Models for Earth Observation. arXiv:2511.10370 (OOD + incerteza + abstencao; inclui burn scars). https://arxiv.org/abs/2511.10370 ; codigo https://github.com/vishalned/SHRUG-FM
- Optimizing Fine-Tuning of Earth Foundation Models via Multidimensional Latin Hypercube Sampling for Small-Scale Burn Scar Identification. Fire 9(4):161, 2026. https://www.mdpi.com/2571-6255/9/4/161
- When Less is More: Evaluating Structural Pruning in Geospatial Foundation Models (Prithvi-L, Clay v1, TerraMind-B). WACV 2026 Workshop CV4EO. https://openaccess.thecvf.com/content/WACV2026W/CV4EO/papers/Said_When_Less_is_More_Evaluating_Structural_Pruning_in_Geospatial_Foundation_WACVW_2026_paper.pdf
- PANGAEA: A Global and Inclusive Benchmark for Geospatial Foundation Models. arXiv:2412.04204. https://arxiv.org/abs/2412.04204
- Brown et al. AlphaEarth Foundations: An embedding field model... arXiv:2507.22291 (embeddings anuais 10 m, 64-d, 2017-2025, no Earth Engine e GCS). https://arxiv.org/abs/2507.22291 ; https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL

## Brasil: Caatinga e Cerrado
- Alencar et al. Long-Term Landsat-Based Monthly Burned Area Dataset for the Brazilian Biomes Using Deep Learning. Remote Sensing 14(11):2510, 2022. https://doi.org/10.3390/rs14112510
- Mapping Burned Area in the Caatinga Biome: Employing Deep Learning Techniques. Fire 7(12):437, 2024 (DNN/MLP sobre mosaicos Landsat min-NBR, 1985-2023). https://www.mdpi.com/2571-6255/7/12/437
- MapBiomas Fogo, ATBD Colecao 4 (Landsat 1985-2024, DNN). https://brasil.mapbiomas.org/wp-content/uploads/sites/4/2025/06/ATBD-MapBiomas-Fogo-Colecao-4.pdf
- MapBiomas Monitor do Fogo (mensal, Sentinel-2 10 m desde 2019, MLP; area potencial = buffer de 5 km em torno dos focos INPE). https://old-brasil.mapbiomas.org/en/metodo-mapbiomas-monitor-do-fogo/
- The drivers of fire in the Caatinga Biome in Brazil. Forest Ecology and Management, 2024. https://www.sciencedirect.com/science/article/abs/pii/S0378112724005723
- Fire and the Vulnerability of the Caatinga Biome to Droughts and Heatwaves. Atmosphere 17(1):46, 2025. https://www.mdpi.com/2073-4433/17/1/46
- How well do global burned area products represent fire patterns in the Brazilian Savannas biome? An accuracy assessment of the MCD64 collections. JAG, 2019. https://www.sciencedirect.com/science/article/abs/pii/S0303243419300248
- A comprehensive characterization of MODIS daily burned area mapping accuracy across fire sizes in tropical savannas (Cerrado 2015; Dice ~80% para >500 ha e <36% para <250 ha). https://researchportal.ulisboa.pt/en/publications/a-comprehensive-characterization-of-modis-daily-burned-area-mappi/
- Assessing VIIRS capabilities to improve burned area mapping over the Brazilian Cerrado. IJRS, 2020. https://doi.org/10.1080/01431161.2020.1771791
- Predicting Active Fire Occurrence in the Brazilian Cerrado Using ConvLSTM Networks... REIC, 2026. https://doi.org/10.5753/reic.2026.7053

## Referencia de "pequenos fogos" com Sentinel-2
- Roteta et al. Development of a Sentinel-2 burned area algorithm: Generation of a small fire database for sub-Saharan Africa. RSE 222:1-17, 2019. https://doi.org/10.1016/j.rse.2018.12.011

## GOES-16 / geoestacionario
- Xu et al. Improvements in high-temporal resolution active fire detection and FRP retrieval over the Americas using GOES-16 ABI with the FTA algorithm. Science of Remote Sensing, 2021 (omissao ~68% vs MODIS; maioria dos fogos <~30 MW nao detectados). https://doi.org/10.1016/j.srs.2021.100016
- Hall et al. Validation of GOES-16 ABI and MSG SEVIRI active fire products. JAG, 2019. https://doi.org/10.1016/j.jag.2019.101928
- Geostationary active fire products validation: GOES-17 ABI, GOES-16 ABI, and Himawari AHI. IJRS, 2023. https://www.tandfonline.com/doi/full/10.1080/01431161.2023.2217983
- Zhao & Ban. GOES-R Time Series for Early Detection of Wildfires with Deep GRU-Network. Remote Sensing 14(17):4347, 2022 (inclui testes no Brasil). https://www.mdpi.com/2072-4292/14/17/4347
- Kang et al. Toward an adaptable deep-learning model for satellite-based wildfire monitoring with consideration of environmental conditions. RSE, 2023. https://doi.org/10.1016/j.rse.2023.113814
- Spectral and diurnal temporal suitability of GOES ABI reflectance for burned area mapping. JAG, 2021. https://www.sciencedirect.com/science/article/pii/S0303243420309144
- Chen et al. Systematically tracking the hourly progression of large wildfires using GOES satellite observations (GOFER). ESSD 16:1395, 2024. https://essd.copernicus.org/articles/16/1395/2024/
- Deep Learning Approach to Improve Spatial Resolution of GOES-17 Wildfire Boundaries Using VIIRS Satellite Data. Remote Sensing 16(4):715, 2024. https://doi.org/10.3390/rs16040715
- Pletsch et al. Using GOES-16 Time Series to characterize near real-time active fires in Cerrado. GeoInfo 2019. http://mtc-m16d.sid.inpe.br/col/sid.inpe.br/mtc-m16d/2019/11.27.13.36/doc/66-77.pdf

## Propagacao, PINN e assimilacao
- Gerard, Zhao, Sullivan. WildfireSpreadTS: A dataset of multi-modal time series for wildfire spread prediction. NeurIPS 2023 Datasets & Benchmarks (607 eventos, so EUA). https://proceedings.neurips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf
- Physics-informed neural networks for parameter learning of wildfire spreading. arXiv:2406.14591. https://arxiv.org/abs/2406.14591
- Generative Algorithms for Fusion of Physics-Based Wildfire Spread Models with Satellite Data for Initializing Wildfire Forecasts. AIES, 2024. https://doi.org/10.1175/AIES-D-23-0087.1
- Generative Algorithms for Wildfire Progression Reconstruction from Multi-Modal Satellite Active Fire Measurements and Terrain Height. arXiv:2506.10404. https://arxiv.org/abs/2506.10404
- Towards Data Assimilation in Level-Set Wildfire Models Using Bayesian Filtering. arXiv:2206.08501. https://arxiv.org/abs/2206.08501
- The distributed strategy for asynchronous observations in data-driven wildland fire spread prediction. IJWF, 2024. https://doi.org/10.1071/wf23165

## Codigo/pesos conferidos (HTTP 200 em 10/12/2026)
TerraTorch https://github.com/IBM/terratorch ; Clay https://github.com/Clay-foundation/model e https://huggingface.co/made-with-clay/Clay ; TerraMind-1.0-base https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base ; SSL4EO-S12 https://github.com/zhu-xlab/SSL4EO-S12 ; ELMFIRE https://github.com/lautenberger/elmfire ; WRF-SFIRE https://github.com/openwfm/WRF-SFIRE ; WildfireSpreadTS https://github.com/SebastianGer/WildfireSpreadTS
