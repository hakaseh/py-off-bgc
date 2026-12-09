---
title: 'py-off-bgc: A Python-based offline simulator for ocean biogeochemistry'
tags: 
  - Numerical modelling
  - Python
  - Oceanography
  - Marine biogeochemistry

authors:
  - name: Hakase Hayashida
    orcid: 0000-0002-6349-4947
    affiliation: 1
    corresponding: true
  - name: Sudeep Das
    orcid: 0000-0001-8207-8351
    affiliation: 1
affiliations:
  - name: Japan Agency for Marine-Earth Science and Technology (JAMSTEC), Yokohama, Japan
    index: 1

date: 1 January 2027
bibliography: paper.bib
---

# Summary

**Py-off-bgc** is a general framework for conducting three-dimensional numerical simulation of ocean biogeochemistry using prescribed seawater temperature, salinity, and horizontal velocity fields that can be derived from ocean reanalysis and forecast products. This offline approach allows independent biogeochemical model development without legacy Fortran coding, while permitting flexible coupling to any combination of forcing data and a biogeochemical model. Written entirely in Python and using state-of-the-art libraries, **py-off-bgc** is also made practical for students and early-career ocean professionals [@li_early_2025] interested in ocean biogeochemical modelling. As such, **py-off-bgc** contributes to both a *predicted* ocean and an *accessible* ocean we want by 2030 described by [the United Nations Decade of Ocean Science for Sustainable Development](https://oceandecade.org).

# Statement of need

Ocean reanalysis refers to state estimates of ocean variables such as temperature and salinity by integrating observations into numerical models. With increasing computational resources and observing systems, various institutions around the world generate ocean reanalysis products that are used for understanding the historical and present ocean climate, as well as for initializing seasonal-to-decadal forecasts [@balmaseda_ocean_2015]. However, nearly all these products are limited to physical variables, therefore our understanding on the biogeochemical properties of the ocean lags behind and their predicability remain largely unxplored despite their significance in the Earth system.

Here we introduce **py-off-bgc**, a general framework that allows to run an ocean biogeochemical model *offline*, which means that the transport of biogeochemical tracers is calculated using seawater temperature, salinity, and horizontal velocity derived from a reanalysis or forecast product. This offline approach is flexible, as users can choose any combination of the input data (ocean physics) and the output model (ocean biogeochemistry), providing opportunities for potential use cases of reanalysis and forecast products in biogeochemical modelling. Hence, **py-off-bgc** aims to fill the major gap in operational capability of ocean state estimate and prediction.

Another remarkable feature of **py-off-bgc** is that it is written entirely in Python, instead of Fortran as in nearly all existing numerical ocean models. Many students and early-career ocean professionals are more familiar with Python and other similar interpreted languages than compiled languages such as Fortran. Therefore, **py-off-bgc** may be a suitable software for getting started with ocean biogeochemical modelling and addressing research questions that require numerical experiments.


# State of the field

Most numerical ocean models include offline configurations for biogeochemistry, but they are limited to work only internally. To our knowledge, the only general offline framework built to work with any model is the transport matrix method [e.g., @khatiwala_computational_2007], but it requires a deep understanding of advanced linear algebra and computational mathematics to implement and use. In other words, there is no software that allows to simulate ocean biogeochemistry simply by providing the output of any ocean circulation model such as ocean reanalysis products which are becoming increasingly available [@balmaseda_ocean_2015]. **Py-off-bgc** is therefore designed with practicality in mind to provide a framework that enables offline biogeochemical simulation with a minimum requirement of daily-mean 3D fields of seawater temperature, salinity, and horizontal velocity in netCDF format.

To our knowledge, the Operational Mercator Ocean biogeochemical global ocean analysis and forecast system at 1/4 degree[^1] is the only existing model that provides both the reanalysis and forecast of global ocean biogeochemistry. The system updates the reanalysis and 10-day prediction every day. Beyond this lead time, the SINTEX-F2bio system recently initiated an operational seasonal prediction of global sea surface chlorophyll-a and nitrate up to 7 months in advance which is updated monthly based on a 10-member ensemble [@doi_seasonal_2026]. Additionally, there are several regional systems providing reanalysis and sub-seasonal forecasts of ocean biogeochemistry [@fennel_advancing_2019]. However, the reanalysis and forecast products of ocean biogeochemistry and use cases of biogeochemical ocean observations are still significantly limited compared to their physical ocean counterparts. **Py-off-bgc** aims to contribute to the existing collection and advancing the operational capability of ocean biogeochemical modelling.

[^1]: Global Ocean Biogeochemistry Analysis and Forecast. E.U. Copernicus Marine Service Information (CMEMS). Marine Data Store (MDS). DOI: 10.48670/moi-00015 (Accessed on 17 NOV 2026)


# Software design

## Python

Nearly all numerical ocean models are written in Fortran, even though interpreted programming languages such as Python are more intuitive and becoming computationally competitive with compiled languages [@hafner_veros_2018]. This tradition can be a bottleneck in getting started with ocean modelling particularly for those who are trained in Python or similar modern languages. **Py-off-bgc** is written solely in Python to make it accessible to students and ECOPs who are more familiar with Python than Fortran. A major advantage of Python is the availability of software libraries that can be easily adapted and updated. In particular, **py-off-bgc** uses the following Python libraries for making it competitive and practical:

* `Taichi` for acceleration of computing to be compatible with Fortran and enabling GPU computing. It also supports automatic differentiation, which can be used for parameter tuning and data assimilation.
* `Xarray` for facilitating I/O of daily 3D ocean data.
* `YAML` for readability of configuration files.

## Governing equations

The governing equations for biogeochemical tracers consist of three terms: advection, diffusion, and source-minus-sink. The first two terms represent tracer transport due to ocean circulation, whereas the last term represents local sources and sinks due to biological and chemical processes, air-sea gas exchange, vertical sinking, and so on [@fennel_ocean_2022].

### Advection and diffusion schemes

Advection in **py-off-bgc** is solved by a 3D Total Variation Diminishing (TVD) scheme designed to maintain both mass conservation and gradient sharpness. To balance numerical stability with high-order accuracy, the solver employs a hybrid directional approach: a Van Leer limiter is applied horizontally to preserve mesoscale fronts and eddies, while a strictly diffusive MinMod limiter is applied vertically to suppress node-to-node numerical dispersion in thin layers. Furthermore, the flux-form advection incorporates a local volume divergence correction (Advective Form) to prevent artificial tracer accumulation when water compresses against solid boundaries. Because the model directly ingests collocated Arakawa A-grid reanalysis velocities, it utilizes a mask-aware spatial filter to eliminate grid-scale divergence artifacts prior to diagnosing vertical velocity via continuity, enforcing strict no-flux coastal boundaries and a rigid-lid sea floor.

Diffusion is handled by an unconditionally stable implicit solver using the Thomas algorithm. The physical mixing strength is governed by a dynamically parameterized vertical eddy diffusivity ($K_z$) array. Within the prescribed Mixed Layer Depth (MLD), $K_z$ is shaped by a K-Profile Parameterization (KPP)-style polynomial function ($6.75 \sigma (1-\sigma)^2$) to simulate intense wintertime convective overturning [@large_oceanic_1994]. Below the mixed layer, the model transitions to a Brunt-Väisälä frequency-dependent ($N^2$) stratification profile [@gargett_vertical_1984], ensuring physically realistic vertical blending across both open ocean and complex coastal topologies.

### Biogeochemical models

The source-minus-sink term is determined by the biogeochemical model of user choice. Currently, we provide support for three models: NEMURO [@kishi_nemurolower_2007], FENNEL06 [@fennel_nitrogen_2006], and SASAI22 [@sasai_physiological_2022]. These are chosen because their equations and parameters are well documented and relatively simple in terms of model complexity. Users can easily add their own biogeochemical models by writing the source code as a *.py* file. In addition, we provide an option to neglect the source-minus-sink (NO_SMS), in which biogeochemical tracers are governed by advection and diffusion only. This may be useful to distinguish the role of physics from biogeochemistry.

## Input forcing data

At the minimum, **py-off-bgc** requires daily-mean 3D ocean temperature, salinity, and horizontal velocity. These are used to calculate vertical velocity, vertical eddy diffusivity, and mixed layer depth needed to solve the advection and diffusion equations. Optionally, users may provide vertical eddy diffusivity instead of parameterizing it. For simulation of photosynthetic growth of phytoplankton, 2D surface downwelling shortwave radiation is needed to calculate light penetration, which can be obtained from atmospheric reanalysis products at sub-daily temporal resolution. For simulation of air-sea gas exchange, 2D surface wind speed is needed, which can be provided either as a combination of zonal and meridional components or the absolute magnitude. For polar regions, 2D sea-ice concentration may be provided to account for the open-water fraction for light penetration and air-sea gas flux. 

A current limitation of **py-off-bgc** is the lack of support for input data that employ non-uniform coordinate systems such as the curvilinear or unstructured horizontal grid as well as the sigma or isopycnal vertical grid. Such input data must be interpolated to a *regular* rectilinear z-coordinate system beforehand. A main trade-off is that fine-scale details on the tracer transport may be lost due to smoothing, while preserving broad-scale features. As ocean reanalysis products are usually provided on a regular grid to make themselves *analysis-ready*, **py-off-bgc** priortizes support for the standard regular grid products. 

## Initial and boundary conditions and restoring

GLODAPv2

# Benchmark results for the northwest Pacific

To demonstrate the simulation capability of **py-off-bgc**, we show the results of a simulation of the NEMURO biogeochemical model [@kishi_nemurolower_2007] in the northwest Pacific forced by the Japan Coastal Ocean Predictability Experiment version 2M (JCOPE2M) reanalysis product [@miyazawa_temperature_2019] and the Japanese 55-year atmospheric reanalysis dataset for driving ocean-sea-ice models (JRA55-do) version 1.6.0 [@tsujino_jra-55_2018]. The spatial coverage is 110°–160°E (480 grid cells) and 10°–60°N (480 grid cells) with 46 vertial layers. Runtime is roughly 4 minutes per simulated day on a system equipped with two Intel Xeon E5-2667 v2 @ 3.30 GHz CPUs (16 physical cores / 32 logical threads). 



# Research impact statement

Earlier versions of **py-off-bgc** were introduced to the global ocean science community at various venues, incluinding the SynObs & Ocean Co-design joint international workshop (August 2026 in Mutsu, Japan), the Oceanographic Society of Japan fall meeting (September 2026 in Shinagawa, Japan), the international Digital Twins of the Ocean Summit (November 2026 in Yokohama, Japan), and the Xiamen Symposium on Marine Environmental Science (January 2027 in Xiamen, China). 

The benchmark results for the northwest Pacific shown above are reproducible using the JCOPE2M data which can be obtained upon request to [the JCOPE consortium](https://www.jamstec.go.jp/jcope/). We also provide a [demo](https://network.mobile.rakuten.co.jp/product/smartphone/moto-g37j/?l-id=product_top_moto-g37j) that can be run on standard laptops. Specifically, it conducts a one-year simulation using the NEMURO biogeochemical model driven by the Copernicus GOEPR ocean reanalysis[^2] and the ERA5 atmospheric reanalysis[^3]. In addition to these use cases, we provide configuration files for other existing ocean reanalysis products including FORA-JPN60 [@usui_four-dimensional_2026], BRAN2020 [@chamberlain_next_2021], and GLORYS12V1 [@jean-michel_copernicus_2021]. After downloading these publicly available datasets, users can run biogeochemical simulation with **py-off-bgc**, helping to expand the use cases of these physics-only ocean renalysis products.

[^2]: Global Ocean Ensemble Physics Reanalysis. E.U. Copernicus Marine Service Information (CMEMS). Marine Data Store (MDS). DOI: 10.48670/moi-00024 (Accessed on 10 DEC 2026)

[^3]: Copernicus Climate Change Service (2023): ERA5 hourly data on single levels from 1940 to present. Copernicus Climate Change Service (C3S) Climate Data Store (CDS). DOI: 10.24381/cds.adbb2d47 (Accessed on 10 DEC 2026)

# AI usage disclosure

Gemini was used for enhancing code writing, while we verified its accuracy through manual review and sometimes by conducting sensitivity experiments.

# Acknowledgements

We thank Hidehiro Fujio for computational assistance for the APL server *Oyashio* and Ruochao Zhang for the operation of JCOPE2M. This work was supported by JSPS KAKENHI Grant Number JP24H02226 and contributes to the *K Program* [Smart Sensing Project](https://www.jamstec.go.jp/smartsensing/j/).

# References


