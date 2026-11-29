# Beyond Pressure Maintenance: Decoding Waterflood Performance and Dynamic Reservoir Connectivity with Graph Neural Networks

### A Volve Field Case Study

**Reservoir engineering · Waterflood surveillance · Interwell connectivity · Interpretable machine learning**

## Executive summary

Water injection can maintain reservoir pressure without ensuring efficient oil displacement or uniform producer performance. This study investigates that distinction using the Volve field dataset, integrating conventional reservoir engineering with capacitance-resistance modeling (CRM), wavelet coherence and temporal graph neural networks (GNNs).

The central question is whether historical multi-well operating data can reveal dynamic injector–producer relationships beyond those already captured by individual producer histories and conventional engineering diagnostics.

The results show that cumulative voidage replacement was close to unity, while oil productivity declined as water cut increased. CRM identified different preferential injector relationships for the two principal producers. Wavelet coherence revealed time-dependent associations. Graph learning provided a complementary test of multi-well information value, but adaptive attention did not consistently outperform simple baselines or recover distinct producer-specific injector weights.

![Animated Volve reservoir connectivity assessment](multimedia/volve_waterflood_gnn_showcase.gif)

*Dynamic visualization of modeled injector influence, production history and simulated water saturation. Connection indicators represent model responses, not measured flow paths or drainage areas.*

## 1. Field and dataset

Volve is a North Sea oil field with publicly released production, injection, pressure and reservoir simulation data. This study uses field history spanning 2007–2016, with two principal injectors (F-4 and F-5) and five producers (F-12, F-14, F-11, F-1 C and F-15 D). F-12 and F-14 form the primary comparison because of their longer operating histories.

The analysis integrates oil, gas and water production, water injection, bottomhole pressure (BHP), reservoir pressure, choke, uptime, fluid properties and reservoir geometry. Measured data are supplemented by documented pressure proxies where necessary.

![Reservoir architecture and saturation](figures/Figure_01_Reservoir_Architecture.png)

*Figure 1. Reservoir permeability and initial/final simulated water saturation on a selected model layer. Well markers are reference coordinates rather than layer-specific completion locations.*

## 2. Integrated methodology

| Stage | Method | Engineering question |
|---|---|---|
| Field surveillance | Material balance and voidage replacement | Was reservoir withdrawal compensated by injection? |
| Well surveillance | Drawdown, productivity index, water cut and GOR | How did individual producer deliverability evolve? |
| Dynamic connectivity | CRM and pressure-corrected CRM | Which injector histories explain producer response? |
| Time-frequency analysis | Wavelet coherence and phase | When and at what periods do associations occur? |
| Multi-well learning | LSTM, uniform aggregation and GATv2 | Does injector information add value beyond local history? |
| Explainability | SHAP, injection perturbation and integrated gradients | Which inputs influence model output, and how robustly? |

The workflow separates physical interpretation from statistical association. Engineering diagnostics establish the context; machine learning tests whether the observed relationships can be learned and generalized.

## 3. Field waterflood performance

| Field metric | Result |
|---|---:|
| Cumulative oil production | 10.04 million Sm³ |
| Cumulative water production | 15.32 million Sm³ |
| Cumulative water injection | 30.33 million Sm³ |
| Final cumulative voidage replacement ratio | 1.009 |

Voidage replacement compares injected and produced volumes at reservoir conditions, accounting for fluid formation volume factors and gas withdrawal. A cumulative ratio close to unity indicates broad volumetric compensation, not necessarily complete pressure maintenance or efficient sweep.

Material balance was also evaluated using alternative PVT inputs. The resulting oil-in-place estimates were sensitive to PVT selection and pressure history and are not presented as validated reserves estimates.

![Field waterflood performance](figures/Figure_02_Field_Waterflood_Performance.png)

*Figure 2. Production and injection history, reservoir pressure, voidage replacement and water-cut evolution. The material balance pressure input matches the PAV pressure series across 107 months; the physical origin of its short-term fluctuations has not been independently established.*

## 4. Producer deliverability

Apparent productivity indices were calculated from oil and total liquid rates divided by reservoir-to-bottomhole pressure drawdown:

$$J_o = \frac{q_o}{p_r-p_{wf}}, \qquad J_L = \frac{q_o+q_w}{p_r-p_{wf}}$$

$$f_w = \frac{q_w}{q_o+q_w}$$

| Producer | Correlation: water cut vs. oil PI | Correlation: water cut vs. liquid PI |
|---|---:|---:|
| F-12 | −0.929 | −0.031 |
| F-14 | −0.970 | −0.539 |

Oil productivity declined strongly with increasing water cut, while liquid productivity exhibited different behavior. These correlations are descriptive and partly reflect the mathematical dependence of oil rate on water cut; they do not independently establish formation damage.

F-12 underwent a marked operating transition in late 2014 and early 2015, limiting the applicability of relationships calibrated before the transition.

![Producer deliverability](figures/Figure_03_Producer_Deliverability.png)

*Figure 3. Reservoir pressure, BHP, apparent oil and liquid productivity indices, and water cut. Pressure proxies introduce uncertainty, particularly for F-12.*

## 5. Dynamic interwell connectivity

### Capacitance-resistance modeling

The baseline CRM represents producer liquid-rate response as a lumped first-order system driven by injector rates:

$$\tau_j\frac{dq_j}{dt}+q_j=\sum_i f_{ij}I_i$$

Here, the connectivity coefficient $f_{ij}$ represents the modeled injector contribution and $\tau_j$ is the producer response time constant. The equation is the simplified injection-driven form; pressure-corrected variants were also examined.

| Producer | F-4 coefficient | F-5 coefficient | Time constant (days) |
|---|---:|---:|---:|
| F-12 | 0.539 | 0.293 | 32.6 |
| F-14 | 0.318 | 0.471 | 56.7 |

The baseline model favors F-4 for F-12 and F-5 for F-14. Pressure correction and operating-period selection affect these inferred relationships. Results for shorter-history producers remain exploratory.

### Wavelet coherence

Wavelet coherence complements CRM by resolving associations in both time and frequency. Significance screening, phase analysis and the cone of influence help distinguish persistent relationships from unreliable or operationally sensitive patterns. Coherence is evidence of association, not proof of causality; characteristic periods are not fluid travel times.

![CRM and wavelet connectivity](figures/Figure_04_CRM_Wavelet_Connectivity.png)

*Figure 4. CRM connectivity map, coefficients and time constants, and selected injector–producer wavelet coherence maps. Map connections are schematic.*

## 6. Temporal graph neural networks

The directed graph represents two injectors and up to five producers. Separate LSTM encoders process 180-day histories of injector and producer operating variables. A residual decoder estimates the correction to a historical persistence baseline for the next 30-day average on-stream liquid rate.

Three configurations isolate the incremental value of injector information:

- **Local LSTM:** producer history only.
- **Uniform graph aggregation:** equal weighting of injector representations.
- **GATv2:** learned, producer-conditioned injector attention.

CatBoost models with local and injection features provide additional tabular comparisons. The primary objective is connectivity investigation rather than long-term production forecasting.

| Experiment | Training | Validation | Test | Producers |
|---|---|---|---|---|
| A: Pre-transition | Through 2012 | 2013 | Jan–Oct 2014 | F-12, F-14 |
| B: Full history | Through Oct 2014 | Nov 2014–2015 | 2016 | Five producers |

Chronological partitions, training-only scaling and complete target-window separation were used. Experiment A test results were examined during development and are therefore exploratory rather than a completely untouched independent evaluation.

### Chronological test performance

| Model | Experiment A macro RMSE (Sm³/d) | Experiment B macro RMSE (Sm³/d) |
|---|---:|---:|
| Persistence | 206.01 | 108.37 |
| CatBoost — local | 342.62 | 1,322.72 |
| CatBoost — injection | 349.93 | 1,446.73 |
| Local LSTM | 214.08 | 112.51 |
| Uniform graph aggregation | **203.26** | 110.47 |
| GATv2 | 215.00 | **106.99** |

Uniform aggregation improved on persistence by approximately 1.33% in Experiment A; GATv2 was approximately 4.36% worse. In Experiment B, GATv2 improved on persistence by approximately 1.28%. These are modest gains, not evidence of consistently superior graph learning. The experiments differ in well population and operating period, and absolute errors should not be compared directly across experiments. CatBoost and residual LSTM models also differ in target formulation, so their comparison is not an architecture-only test.

![GNN architecture and performance](figures/Figure_05_GNN_Architecture_Performance.png)

*Figure 5. Temporal graph architecture, spatial topology, test performance and validation robustness across five random seeds.*

## 7. Integrated connectivity and explainability

The learned graph representation for producer $j$ aggregates injector embeddings $h_i$ using attention weights $\alpha_{ij}$:

$$m_j=\sum_i\alpha_{ij}h_i, \qquad \sum_i\alpha_{ij}=1$$

Attention weights describe information aggregation, not physical flow allocation. Equal weights can still produce different output contributions when injector embeddings differ.

The study compares CRM coefficients, SHAP attribution, GATv2 attention, injection perturbation and integrated gradients. Injection perturbation evaluates the model response to ±10% changes in historical positive injection rates while holding other inputs fixed. Integrated gradients assess input influence relative to a reference and resolve that influence across the historical input window.

![Integrated connectivity assessment](figures/Figure_06_Integrated_Connectivity_Assessment.png)

*Figure 6. Comparison of normalized method-specific shares, signed injection perturbation responses and integrated-gradient lag profiles. Shares are not physically equivalent across methods; lag profiles are not hydraulic travel times.*

Integrated gradients differentiated injector inputs more strongly than attention, but the perturbation response-to-seed-variability ratios remained below unity for both principal producers in Experiment A validation and testing. Consequently, modeled injection sensitivities are not robust quantitative estimates of physical connectivity.

## 8. Attention discrimination and robustness

Normalized attention entropy is defined as:

$$H_j=-\frac{\sum_i\alpha_{ij}\ln\alpha_{ij}}{\ln N_I}$$

An entropy of one indicates uniform weighting. Matched-date producer discrimination is measured by the absolute difference in F-4 attention between F-12 and F-14.

| Experiment A test diagnostic | F-12 | F-14 |
|---|---:|---:|
| Mean F-4 attention | 47.58% | 47.52% |
| Mean F-5 attention | 52.42% | 52.48% |
| Temporal standard deviation | 1.08 pp | 1.04 pp |
| Mean seed standard deviation | 3.21 pp | 3.76 pp |
| Normalized ensemble attention entropy | 0.9980 | 0.9979 |

Matched-date ensemble producer discrimination decreased from approximately 0.74 percentage points during training to 0.13 during testing. Seed variability was substantially greater than producer discrimination.

![Graph attention robustness](figures/Figure_07_Graph_Attention_Robustness.png)

*Figure 7. Temporal attention, individual seed distributions, entropy deficit and producer discrimination relative to seed variability.*

The trained GATv2 mechanism approached uniform ensemble aggregation and did not reliably distinguish producer-specific injector relationships through attention. This is a substantive negative result. It does not establish that physical injector effects are equal or that the architecture is inherently unsuitable for reservoir applications.

## 9. Principal engineering findings

1. **Voidage replacement is not sweep efficiency.** Near-unity cumulative VRR coexisted with increasing water cut and declining oil productivity.
2. **Producer behavior is heterogeneous.** F-12 and F-14 exhibited different liquid deliverability trends and operating responses.
3. **Connectivity is dynamic and model-dependent.** CRM and wavelet coherence provide complementary evidence, with relationships changing across operating periods.
4. **Local history is a strong baseline.** Graph learning added limited and inconsistent test-period skill beyond persistence.
5. **Attention is not transmissibility.** Near-uniform attention and weak producer discrimination prevent direct physical interpretation of learned weights.
6. **Explainability requires robustness checks.** Perturbation and attribution results must be evaluated against model initialization variability and engineering evidence.

## 10. Limitations

- Reservoir pressure and BHP include proxies; their uncertainty propagates into drawdown, PI and material balance.
- Material balance oil-in-place estimates are sensitive to PVT selection and pressure history.
- CRM coefficients and time constants depend on model formulation and operating period.
- Wavelet coherence and ML attribution do not independently establish hydraulic communication or causality.
- Correlated injector operations and information already present in producer histories may limit identification of incremental injector effects; these explanations have not been independently isolated.
- Experiment A test data informed development decisions, limiting claims of independent generalization.
- Reservoir geometry and simulated saturation provide context, not proof of fault transmissibility or actual fluid paths.

## 11. Repository contents

```text
.
├── README.md
├── figures/       # Seven integrated engineering and ML figures
└── multimedia/
    └── volve_waterflood_gnn_showcase.gif
```

This repository is a technical case-study showcase, not a fully reproducible computational release. Raw datasets, internal notebooks and trained model checkpoints are not included.

## 12. Conclusion

The Volve case study demonstrates the value of combining conventional reservoir engineering with modern temporal graph learning without treating statistical model outputs as physical measurements. CRM, wavelet coherence and well surveillance provide complementary evidence of evolving waterflood behavior. Graph learning tests the incremental information available from multi-well histories, while explainability and seed diagnostics expose the limits of the learned relationships.

The central contribution is an integrated, engineering-led workflow for assessing waterflood performance and dynamic reservoir connectivity, including explicit evaluation of where machine learning does **not** provide reliable additional insight.

## Data source and methodological references

- Equinor. [Volve field dataset](https://www.equinor.com/energy/volve-data-sharing). Public field and reservoir simulation data.
- Havlena, D., and Odeh, A. S. (1963). *The Material Balance as an Equation of a Straight Line*. Journal of Petroleum Technology.
- Yousef, A. A., Gentil, P. H., Jensen, J. L., and Lake, L. W. (2006). *A Capacitance Model To Infer Interwell Connectivity From Production and Injection Rate Fluctuations*. SPE Reservoir Evaluation & Engineering.
- Grinsted, A., Moore, J. C., and Jevrejeva, S. (2004). *Application of the cross wavelet transform and wavelet coherence to geophysical time series*. Nonlinear Processes in Geophysics, 11, 561–566.
- Hochreiter, S., and Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9, 1735–1780.
- Brody, S., Alon, U., and Yahav, E. (2022). [How Attentive are Graph Attention Networks?](https://arxiv.org/abs/2105.14491). ICLR.
- Lundberg, S. M., and Lee, S.-I. (2017). [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874). NeurIPS.
- Sundararajan, M., Taly, A., and Yan, Q. (2017). [Axiomatic Attribution for Deep Networks](https://proceedings.mlr.press/v70/sundararajan17a.html). ICML.


## Acknowledgments

The author gratefully acknowledges the substantial assistance provided by ChatGPT (OpenAI) throughout the development of this project, including literature exploration, theoretical development, methodology design, Python implementation, machine-learning workflows, debugging, visualization, and technical documentation.

This project demonstrates how collaboration between petroleum-engineering domain expertise and AI-assisted computational development can enable comprehensive engineering analyses and accelerate the integration of traditional reservoir engineering with modern data science.

The engineering direction, methodological decisions, model evaluation, and physical interpretation of results were guided and reviewed by the author, who retains responsibility for the final technical content and conclusions.

---

*Engineering interpretation and machine-learning evaluation of the Volve field: a technical portfolio case study.*
