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

**Py-off-bgc** is a general framework for conducting three-dimensional numerical simulation of ocean biogeochemistry using prescribed seawater temperature, salinity, and horizontal velocity fields that can be derived from ocean reanalysis and forecast products. This offline approach allows independent biogeochemical model development without legacy Fortran coding, while permitting flexible coupling to any combination of forcing data and a biogeochemical model. Written entirely in Python and using state-of-the-art libraries, **py-off-bgc** is also made practical for students and early-career ocean professionals [ECOPs; @li_early_2025] interested in ocean biogeochemical modelling. As such, **py-off-bgc** contributes to both a *predicted* ocean and an *accessible* ocean we want by 2030 envisaged by the UN Ocean Decade[^unod].

[^unod]: The United Nations Decade of Ocean Science for Sustainable Development. https://oceandecade.org (Accessed on 10 DEC 2026)

# Statement of need

Ocean reanalysis refers to state estimates of ocean variables such as temperature and salinity by integrating observations into numerical models. With increasing computational resources and observing systems, various institutions around the world generate ocean reanalysis products that are used for understanding the historical and present ocean climate, as well as for initializing seasonal-to-decadal forecasts [@balmaseda_ocean_2015]. However, nearly all these products are limited to physical variables, therefore our understanding on the biogeochemical properties of the ocean lags behind and their predicability remain largely unxplored despite their significance in the Earth system.

Here we introduce **py-off-bgc**, a general framework that allows to run an ocean biogeochemical model *offline*, which means that the transport of biogeochemical tracers is calculated using seawater temperature, salinity, and horizontal velocity derived from a reanalysis or forecast product. This offline approach is flexible, as users can choose any combination of the input data (ocean physics) and the output model (ocean biogeochemistry), providing opportunities for potential use cases of reanalysis and forecast products in biogeochemical modelling. Hence, **py-off-bgc** aims to fill the major gap in operational capability of ocean state estimate and prediction.

Another remarkable feature of **py-off-bgc** is that it is written entirely in Python, instead of Fortran as in nearly all existing numerical ocean models. Many students and early-career ocean professionals are more familiar with Python and other similar interpreted languages than compiled languages such as Fortran. Therefore, **py-off-bgc** may be a suitable software for getting started with ocean biogeochemical modelling and addressing research questions that require numerical experiments.

# State of the field

Most numerical ocean models include offline configurations for biogeochemistry, but they are limited to work only internally. To our knowledge, the only general offline framework built to work with any model is the transport matrix method [e.g., @khatiwala_computational_2007], but it requires a deep understanding of advanced linear algebra and computational mathematics to implement and use. In other words, there is no software that allows to simulate ocean biogeochemistry simply by providing the output of any ocean circulation model such as ocean reanalysis products which are becoming increasingly available [@balmaseda_ocean_2015]. **Py-off-bgc** is therefore designed with practicality in mind to provide a framework that enables offline biogeochemical simulation with a minimum requirement of daily-mean 3D fields of seawater temperature, salinity, and horizontal velocity in netCDF format.

To our knowledge, the Operational Mercator Ocean biogeochemical global ocean analysis and forecast system at 1/4 degree[^copernicus] is the only existing model that provides both the reanalysis and forecast of global ocean biogeochemistry. The system updates the reanalysis and 10-day prediction every day. Beyond this lead time, the SINTEX-F2bio system recently initiated an operational seasonal prediction of global sea surface chlorophyll-a and nitrate up to 7 months in advance which is updated monthly based on a 10-member ensemble [@doi_seasonal_2026]. Additionally, there are several regional systems providing reanalysis and sub-seasonal forecasts of ocean biogeochemistry [@fennel_advancing_2019]. However, the reanalysis and forecast products of ocean biogeochemistry and use cases of biogeochemical ocean observations are still significantly limited compared to their physical ocean counterparts. **Py-off-bgc** aims to contribute to the existing collection and advancing the operational capability of ocean biogeochemical modelling.

[^copernicus]: Global Ocean Biogeochemistry Analysis and Forecast. E.U. Copernicus Marine Service Information (CMEMS). Marine Data Store (MDS). DOI: 10.48670/moi-00015 (Accessed on 17 NOV 2026)

# Software design

## Python

Nearly all numerical ocean models are written in Fortran, even though interpreted programming languages such as Python are more intuitive and becoming computationally competitive with compiled languages [@hafner_veros_2018]. This tradition can be a bottleneck in getting started with ocean modelling particularly for those who are trained in Python or similar modern languages. **Py-off-bgc** is written solely in Python to make it accessible to students and ECOPs who are more familiar with Python than Fortran. A major advantage of Python is the availability of software libraries that can be easily adapted and updated. In particular, **py-off-bgc** uses the following Python libraries for making it competitive and practical:

* Taichi[^taichi] for acceleration of computing to be compatible with Fortran and enabling GPU computing. It also supports automatic differentiation, which can be used for parameter tuning and data assimilation.
* Xarray[^xarray] for facilitating I/O of daily 3D ocean data.
* YAML[^yaml] for readability of configuration files.

[^taichi]: Taichi Lang. https://pypi.org/project/taichi/ (Accessed on 10 DEC 2026)
[^xarray]: Xarray. https://xarray.dev/ (Accessed on 10 DEC 2026)
[^yaml]: YAML Ain't Markup Language. https://yaml.org/ (Accessed on 10 DEC 2026)

## Governing equations

The governing equations for biogeochemical tracers consist of three terms: advection, diffusion, and source-minus-sink. The first two terms represent tracer transport due to ocean circulation, whereas the last term represents local sources and sinks due to biological and chemical processes, air-sea gas exchange, vertical sinking, and so on [@fennel_ocean_2022].

### Advection and diffusion schemes

### Advection and diffusion schemes

Advection in **py-off-bgc** is solved using an explicit 3D Total Variation Diminishing (TVD) scheme designed to preserve gradient sharpness while preventing spurious oscillations. To balance numerical stability with second-order accuracy, the solver employs a directional hybrid limiter approach: a Van Leer flux limiter is applied horizontally to preserve mesoscale fronts and eddies, while a more diffusive MinMod limiter is applied vertically to suppress grid-scale dispersion across thin vertical layers. Interfacial fluxes are computed in conservative flux form and paired with a local velocity-divergence correction (advective form) to preserve tracer constancy and prevent artificial concentration spikes or dilution where residual divergence occurs near solid boundaries. Because the model ingests collocated Arakawa A-grid reanalysis velocities, it applies a mask-aware spatial filter to suppress grid-scale divergence artifacts prior to diagnosing vertical velocity via continuity, enforcing zero-flux coastal and bottom boundaries alongside a rigid-lid sea surface ($w = 0$ at $z = 0$). Explicit horizontal eddy diffusion is omitted, relying instead on the scale-selective numerical dissipation of the TVD flux limiters.

Vertical turbulent diffusion is solved via an unconditionally stable, fully implicit (backward Euler) scheme using a column-parallel Thomas algorithm, enforcing zero-flux Neumann boundary conditions at both the sea surface and the local sea floor. Physical mixing strength is governed by a dynamically parameterized vertical eddy diffusivity ($K_z$) array interpolated onto layer interfaces. Within the prescribed mixed layer depth (MLD), $K_z$ is shaped by a normalized K-Profile Parameterization (KPP)-style cubic function, $6.75\,\sigma(1-\sigma)^2$ with normalized depth $\sigma = |z| / \text{MLD} \in [0, 1]$ [@large_oceanic_1994], representing upper-ocean boundary-layer turbulence including deep wintertime overturning. Below the mixed layer, $K_z$ transitions to a stratification-dependent interior profile scaled by the Brunt–Väisälä frequency ($N^2$) [@gargett_vertical_1984], providing physically realistic vertical mixing across both open-ocean water columns and complex coastal bathymetry.

### Biogeochemical models

The source-minus-sink term is determined by the biogeochemical model of user choice. Currently, we provide support for three models: NEMURO [@kishi_nemurolower_2007], FENNEL06 [@fennel_nitrogen_2006], and SASAI22 [@sasai_physiological_2022]. These are chosen because their equations and parameters are well documented and relatively simple in terms of model complexity. Users can easily add their own biogeochemical models by writing the source code as a *.py* file. In addition, we provide an option to neglect the source-minus-sink (NO_SMS), in which biogeochemical tracers are governed by advection and diffusion only. This may be useful to distinguish the role of physics from biogeochemistry.

## Input forcing data

At the minimum, **py-off-bgc** requires daily-mean 3D ocean temperature, salinity, and horizontal velocity. These are used to calculate vertical velocity, vertical eddy diffusivity, and mixed layer depth needed to solve the advection and diffusion equations. Optionally, users may provide vertical eddy diffusivity instead of parameterizing it. For simulation of photosynthetic growth of phytoplankton, 2D surface downwelling shortwave radiation is needed to calculate light penetration, which can be obtained from atmospheric reanalysis products at sub-daily temporal resolution. For simulation of air-sea gas exchange, 2D surface wind speed is needed, which can be provided either as a combination of zonal and meridional components or the absolute magnitude. For polar regions, 2D sea-ice concentration may be provided to account for the open-water fraction for light penetration and air-sea gas flux. 

A current limitation of **py-off-bgc** is the lack of support for input data that employ non-uniform coordinate systems such as the curvilinear or unstructured horizontal grid as well as the sigma or isopycnal vertical grid. Such input data must be interpolated to a *regular* rectilinear z-coordinate system beforehand. A main trade-off is that fine-scale details on the tracer transport may be lost due to smoothing, while preserving broad-scale features. As ocean reanalysis products are usually provided on a regular grid to make themselves *analysis-ready*, **py-off-bgc** priortizes support for the standard regular grid products. 

## Initial conditions and boundary restoring

Default initial concentrations of macronutrients (nitrate, phosphate, and silicate), dissolved oxygen, dissolved inorganic carbon, and total alkalinity are set to annual climatology of GLODAPv2.2016b [@lauvset_new_2016], whereas all other tracers (organic matter) are set to an arbitrarily small value (0.01 mmol/m$^3$) throughout the model domain. The domain lateral edges act as open boundaries buffered by a Newtonian restoring sponge layer. To prevent unphysical accumulation or depletion of simulated tracers along the lateral, coastal, and bottom boundaries, relaxation toward climatology is applied with restoring timescales of user choice.

# Benchmark results for the northwest Pacific

To demonstrate the simulation capability of **py-off-bgc**, we show the results of a simulation of the NEMURO biogeochemical model [@kishi_nemurolower_2007] in the northwest Pacific forced by the Japan Coastal Ocean Predictability Experiment version 2M (JCOPE2M) reanalysis product [@miyazawa_temperature_2019] and the Japanese 55-year atmospheric reanalysis dataset for driving ocean-sea-ice models (JRA55-do) version 1.6.0 [@tsujino_jra-55_2018]. The spatial coverage is 110°–160°E (480 grid cells) and 10°–60°N (480 grid cells) with 46 vertial layers. Runtime is roughly 4 minutes per simulated day on a system equipped with two Intel Xeon E5-2667 v2 @ 3.30 GHz CPUs (16 physical cores / 32 logical threads). 



# Research impact statement

Earlier versions of **py-off-bgc** were introduced to the global ocean science community at various venues, incluinding the SynObs & Ocean Co-design joint international workshop (August 2026 in Mutsu, Japan), the Oceanographic Society of Japan fall meeting (September 2026 in Shinagawa, Japan), the international Digital Twins of the Ocean Summit (November 2026 in Yokohama, Japan), and the Xiamen Symposium on Marine Environmental Science (January 2027 in Xiamen, China). 

The benchmark results shown above are reproducible after obtaining the neccesary input forcing data[^jcope]. We also provide a [demo](https://network.mobile.rakuten.co.jp/product/smartphone/moto-g37j/?l-id=product_top_moto-g37j) that can be run on standard laptops. Specifically, it conducts a one-year simulation using the NEMURO biogeochemical model driven by the Copernicus GOEPR ocean reanalysis[^goepr] and the ERA5 atmospheric reanalysis[^era5]. In addition to these use cases, we provide configuration files for other existing ocean reanalysis products including FORA-JPN60 [@usui_four-dimensional_2026], BRAN2020 [@chamberlain_next_2021], and GLORYS12V1 [@jean-michel_copernicus_2021]. After downloading these publicly available datasets, users can run biogeochemical simulation with **py-off-bgc**, helping to expand the use cases of these physics-only ocean renalysis products.

[^jcope]: The JCOPE2M data can be obtained upon request to [the JCOPE consortium](https://www.jamstec.go.jp/jcope/), whereas JRA55-do v1.6.0 is available on [input4MIPs](https://climate.mri-jma.go.jp/pub/ocean/JRA55-do/).
[^goepr]: Global Ocean Ensemble Physics Reanalysis. E.U. Copernicus Marine Service Information (CMEMS). Marine Data Store (MDS). DOI: 10.48670/moi-00024 (Accessed on 10 DEC 2026)
[^era5]: Copernicus Climate Change Service (2023): ERA5 hourly data on single levels from 1940 to present. Copernicus Climate Change Service (C3S) Climate Data Store (CDS). DOI: 10.24381/cds.adbb2d47 (Accessed on 10 DEC 2026)

# AI usage disclosure

Gemini was used for enhancing code writing, while we verified its accuracy through manual review and sometimes by conducting sensitivity experiments.

# Acknowledgements

We thank Hidehiro Fujio for computational assistance for the APL server *Oyashio* and Ruochao Zhang for the operation of JCOPE2M. This work was supported by JSPS KAKENHI Grant Number JP24H02226 and contributes to the K-Program Smart Sensing Project[^smart].

[^smart]: Development of technologies for continuous monitoring from the sea surface to the seabed and automatic identification of underwater sound sources. https://www.jamstec.go.jp/smartsensing/j/ (Accessed on 10 DEC 2026)

# References


