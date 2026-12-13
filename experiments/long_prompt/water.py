"""Convert measured energy to estimated water consumption.

Water is not measured: it is energy times published water factors, following
Li, Yang, Islam & Ren, "Making AI Less Thirsty" (arXiv:2304.03271v5):

    water = E_server * (WUE_onsite + PUE * EWIF_offsite)

  WUE_onsite    litres evaporated cooling the data centre, per kWh of server energy
  EWIF_offsite  litres consumed by power stations, per kWh of electricity drawn
  PUE           facility energy / server energy (cooling, power conversion), applied to off-site only

All factors are consumption (water evaporated, not returned), except where noted.
Our energy is GPU-only, so these figures understate the whole server (CPU, memory, network).

Sources checked 30 Oct 2026; [S] = seen only in secondary sources, verify before citing.
"""

J_PER_KWH = 3.6e6

SCENARIOS = {
    # best hyperscaler fleets, low-water grid
    "low": {"wue": 0.20, "ewif": 1.29, "pue": 1.09,
            "why": "WUE: Meta 2023 fleet 0.20 [S] (AWS 0.12, Microsoft 0.30 are withdrawal); "
                   "EWIF: Texas grid, Li et al. Table 1; PUE: Google fleet 2024-25"},
    # US averages used by Li et al., so results compare directly with the most-cited AI water paper
    "central": {"wue": 0.55, "ewif": 3.14, "pue": 1.17,
                "why": "Li et al. US averages: WUE 0.55, EWIF 3.14 (Reig et al., WRI 2020), PUE 1.17"},
    # evaporative cooling, LBNL 2024 grid factor, industry-average facility
    "high": {"wue": 1.15, "ewif": 4.35, "pue": 1.54,
             "why": "WUE: Google fleet consumption 2024 (Elsworth et al. 2025); EWIF: LBNL 2024 US grid "
                    "via Li et al.; PUE: Uptime 2025 survey [S]. Hydro-heavy grids reach EWIF 9.5"},
}


def litres_per_kwh(s):
    f = SCENARIOS[s]
    return f["wue"] + f["pue"] * f["ewif"]


def ml(joules, s="central"):
    """Estimated water in millilitres for this much server energy."""
    if joules is None:
        return None
    return joules / J_PER_KWH * litres_per_kwh(s) * 1000


def factors_note():
    lines = ["Water is estimated, not measured: energy x (on-site cooling water + PUE x power-station water), "
             "the method of Li et al. 'Making AI Less Thirsty'. GPU energy only, so a lower bound for the "
             "whole server. Scenarios (litres per kWh):", ""]
    for name, f in SCENARIOS.items():
        lines.append(f"- **{name}**: {litres_per_kwh(name):.2f} L/kWh = on-site {f['wue']} + PUE {f['pue']} "
                     f"x off-site {f['ewif']}. {f['why']}.")
    return lines
