# ORC Hāwea groundwater model

This is a conversion of Otago Regional Council’s published [3d_v1d MODFLOW-NWT model](https://github.com/Komanawa-Solutions-Ltd/Z22031HAW_hawea-model/tree/1e76483203312c3666c8fc54b441df96a1f33a8d/optimisation/final_opt_models/3d_v1d) and an independent calibration experiment. The three-layer model covers the Hāwea aquifer and Maungawera Valley on a 100 m grid. It has 32,436 active cells, 419 stream reaches, 534 well records and 375 active lake connections. One steady period and 258 transient weeks make up 1,807 steps.

[MF6 inputs](hawea-mf6.zip) · [DarcyWarp model](model.dw) · [Reproduction and assumptions](METHODS.md) · [Original licence](ORC-LICENSE.txt)

Both inputs retain the published conductivity field. Run the simulation from `model/mfsim.nam` with MODFLOW 6.6.2 or use `python run_dw.py` for the CPU benchmark. The supplied DarcyWarp runner uses a converged MF6 steady solution to initialise Newton iteration.

## How to interpret the comparison

The main questions are how far the translation moves groundwater heads, whether a field fitted to selected records forecasts later observations, and how much uncertainty remains once those observations have been used. The original NWT model was calibrated to the same archive. Data withheld from these new fits help evaluate incremental changes. They cannot establish independent site validation.

## Data credit

© 2023 Otago Regional Council. The inputs and derived data are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include NWT to MF6 and DarcyWarp conversion, stream exchange representation, smoothing of pumping reductions near dry cells, new simulations and statistical analysis. No endorsement by the council or original developers is implied.
