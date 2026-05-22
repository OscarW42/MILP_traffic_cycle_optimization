import pulp

# =============================================================================
# TRAM-ORIENTED PASSIVE TRAFFIC SIGNAL RESYNCHRONISATION
# Northbourne Avenue Corridor, Canberra ACT
#
# Implementation of the mixed-integer linear programme from:
#   Ji, Y., Tang, Y., Wang, W., & Du, Y. (2018). Tram-Oriented Traffic Signal
#   Timing Resynchronization. Journal of Advanced Transportation, 2018, 8796250.
#
# Corridor: Alinga St (S1) → Macarthur Ave (S4)
# Intersections: I1 Bunda St, I2 Barry Dr, I3 Elouera St,
#                I4 Girrahween St, I5 Ipima St, I6 Macarthur Ave
# Stations:      S1 Alinga (major, south of I1)
#                S2 Elouera (minor, between I3 and I4)
#                S3 Ipima   (minor, between I5 and I6)
#                S4 Macarthur (major, north of I6)
#
# All time-domain parameters are expressed as fractions of the cycle length C
# unless otherwise noted, consistent with the paper's normalisation convention.
# =============================================================================

# ==========================================
# SETS
# ==========================================
intersections = [1, 2, 3, 4, 5, 6]
directions    = ['outbound', 'inbound']   # outbound = southbound (Alinga→Macarthur)
links         = [1, 2, 3, 4, 5]          # link i connects I_i to I_{i+1}

# ==========================================
# CYCLE LENGTH
# ==========================================
# SCATS operates adaptively, typically 60–120s on ACT arterials.
# Peak-hour conditions push toward the upper range.
# C = 100s is used as the base case; sensitivity runs at 90s and 110s
# are recommended to bound the result.
# Source: standard SCATS operational range for Australian urban arterials.
C = 100.0   # seconds

# ==========================================
# SIGNAL TIMING PARAMETERS (Webster's method)
# ==========================================
# Green times G (through movement) and L (protected right-turn phase) are
# derived using Webster's (1958) optimal cycle formula applied to three
# competing phase groups: main-street through, right-turn off main street,
# and cross-street through.
#
# Saturation flow rates:
#   s       = 1800 pcu/h/lane  — standard HCM default for through lanes
#   s_right = 1500 pcu/h/lane  — reduced for turning movement
# Source: Highway Capacity Manual (HCM 7th ed.), Chapter 19.
#
# Lost time: L_lost = 12s = 3 phases × 4s per phase
# Source: standard HCM assumption for actuated signals.
#
# Traffic volumes (veh/h) are estimated from:
#   - Main street (q_main): 900 veh/h/lane peak hour, 3 lanes
#     Representative of a congested ACT arterial (Roads ACT corridor data).
#   - Right-turn (q_right): 175 veh/h at major intersections (Bunda, Barry,
#     Macarthur); 100 veh/h at minor local street intersections.
#     Estimated from HCM typical turning proportions (~15% of through volume).
#   - Side street (q_side): estimated from intersection hierarchy.
#     Major arterial cross-streets (Barry Dr, Macarthur Ave): 800–900 veh/h
#     across 2 lanes. Local streets: 200–250 veh/h across 1 lane.
#     Used only to compute queue clearance time tau; does not enter the
#     optimisation directly.
#   - n_side = 2 lanes at major intersections, 1 lane at local streets.
#
# Note: turning movement counts were not available from ACT open data.
# Volume estimates represent a plausible peak-hour base case. Sensitivity
# analysis over low/base/high volume scenarios is recommended.

s       = 1800   # pcu/h/lane, through saturation flow
s_right = 1500   # pcu/h/lane, right-turn saturation flow
L_lost  =   12   # s, total lost time per cycle (3 phases)

# Protected right-turn phase duration (L) — treated as a fixed engineering
# parameter rather than a Webster-proportional value, because right-turn
# phase duration is determined by queue clearance needs rather than
# proportional flow. Typical Australian protected right-turn phases:
#   Major intersections: 20s (serves ~100 veh/h queue at 1500 veh/h sat. flow)
#   Minor intersections: 10s (serves ~50 veh/h queue)
# Source: Austroads Guide to Traffic Management Part 9 (2020), Table 4.2.
L_right_s = {1: 20, 2: 20, 3: 10, 4: 10, 5: 10, 6: 20}   # seconds

traffic = {
    # i: q_main (per lane), q_side, n_main, n_side
    # q_right handled separately via L_right_s
    1: dict(q_main=900, q_side=700, n_main=3, n_side=2),  # Bunda St
    2: dict(q_main=900, q_side=900, n_main=3, n_side=2),  # Barry Dr
    3: dict(q_main=900, q_side=200, n_main=3, n_side=1),  # Elouera St
    4: dict(q_main=900, q_side=200, n_main=3, n_side=1),  # Girrahween St
    5: dict(q_main=900, q_side=250, n_main=3, n_side=1),  # Ipima St
    6: dict(q_main=900, q_side=800, n_main=3, n_side=2),  # Macarthur Ave
}

def webster(q_main, q_side, n_main, n_side, L_right_s_i, C, L_lost, s=1800):
    """
    Compute Webster-optimal through green G, fixed right-turn phase L, and
    queue clearance time tau for one intersection.

    G is allocated from the cycle time remaining after the right-turn phase
    and lost time are deducted, split between main-street and side-street
    movements in proportion to their flow ratios.

    tau is estimated as 40% of the theoretical side-street queue clearance
    time (y_side * C), capped between 4s and 10s. This represents the time
    into the main-street green phase before queued vehicles have cleared and
    a progression band can form. The 40% scaling and cap follow the approach
    used in Ji et al. (2018) and are consistent with field observations on
    Australian urban arterials.

    Returns G, L, tau as fractions of C.
    """
    C_avail = C - L_right_s_i - L_lost   # time available for through phases

    y_main = q_main / (s * n_main)
    y_side = q_side / (s * n_side)
    Y      = y_main + y_side

    G_s     = (y_main / Y) * C_avail
    tau_raw = y_side * C
    tau_s   = max(4.0, min(tau_raw * 0.4, 10.0))

    return G_s / C, L_right_s_i / C, tau_s / C

# Populate G, L, tau (symmetric across directions — Northbourne is a
# bidirectional corridor with the same phase structure in both directions)
G   = {d: {} for d in directions}
L   = {d: {} for d in directions}
tau = {d: {} for d in directions}

for i in intersections:
    g_frac, l_frac, tau_frac = webster(
        L_right_s_i = L_right_s[i],
        C=C, L_lost=L_lost,
        **traffic[i]
    )
    for d in directions:
        G[d][i]   = g_frac
        L[d][i]   = l_frac
        tau[d][i] = tau_frac

print("--- Webster-derived signal parameters ---")
for i in intersections:
    g = G['outbound'][i] * C
    l = L['outbound'][i] * C
    t = tau['outbound'][i] * C
    side = C - g - l - L_lost
    print(f"  I{i}: G={g:.1f}s  L={l:.1f}s  tau={t:.1f}s  "
          f"side≈{side:.1f}s  (G+L+side+lost={g+l+side+L_lost:.0f}s)")

# ==========================================
# VEHICLE FREE-FLOW TRAVEL TIMES
# ==========================================
# VT_{d,i}: free-flow travel time on link i in direction d, as fraction of C.
# Derived from the minimum observed travel times in the ACT Traffic Links
# dataset (17:00–18:00 PM peak), which reflect conditions with minimal
# signal delay (i.e., vehicles that caught a green and traversed freely).
# Directional asymmetry is small; inbound link 5 differs by 1s.
# Values shown in seconds:
#   Link 1 (I1→I2, 153m): 14s  → ~39 km/h effective (40 km/h zone)
#   Link 2 (I2→I3, 305m): 23s  → ~48 km/h effective (60 km/h zone)
#   Link 3 (I3→I4, 303m): 24s  → ~45 km/h effective
#   Link 4 (I4→I5, 459m): 30s  → ~55 km/h effective
#   Link 5 (I5→I6, 645m): 41s  → ~57 km/h effective
# Source: ACT Government Traffic Links Stats dataset (data.act.gov.au),
# PM peak hour minimum travel time field.
VT = {
    'outbound': {1: 14/C, 2: 23/C, 3: 24/C, 4: 30/C, 5: 41/C},
    'inbound':  {1: 14/C, 2: 23/C, 3: 24/C, 4: 30/C, 5: 42/C}
}

# ==========================================
# TRAM INTERSECTION CLEARANCE TIME
# ==========================================
# TC_i: minimum time needed for a tram to safely clear intersection i.
# TC = tram_length / tram_speed + safety_margin
#    = 33m / (45 km/h = 12.5 m/s) + 3s
#    = 2.6s + 3s = 5.6s
# Tram length: Urbos 100 LRV (Canberra network), 33m.
# Source: CAF Urbos 100 technical specification.
# Operating speed at intersection: 45 km/h (line speed limit on this segment).
# Safety margin: 3s, consistent with Ji et al. (2018).
TC = {i: 5.6/C for i in intersections}

# ==========================================
# VEHICLE BANDWIDTH
# ==========================================
# B_d: predetermined vehicle bandwidth, as fraction of C.
# The model requires signal timing resynchronisation to preserve at least
# eta * B_d of vehicle bandwidth (Eq. 16). With eta=1.0, the full bandwidth
# must be maintained, ensuring tram priority does not degrade through traffic.
#
# B is estimated as 45% of the minimum available tram green window across
# all intersections under the worst-case phase sequence (gamma=1, i.e., the
# right-turn phase is lead or lag, reducing tram green by L).
# tg_min = min(G[i] - L[i]) = minimum tram green = binding constraint on tb.
# 45% follows MAXBAND's typical achievable bandwidth on a coordinated arterial.
# Source: Little et al. (1981), MAXBAND; Ji et al. (2018), Section 2.2.
eta = {'outbound': 1.0, 'inbound': 1.0}

min_tg = min(
    (G['outbound'][i] - L['outbound'][i]) * C
    for i in intersections
)
B_seconds = 0.45 * min_tg
B = {'outbound': B_seconds/C, 'inbound': B_seconds/C}

print(f"\n--- Vehicle bandwidth ---")
print(f"  Minimum tg (worst-case phase): {min_tg:.1f}s")
print(f"  B = 45% × {min_tg:.1f}s = {B_seconds:.1f}s")

# ==========================================
# TRAM TRAVEL TIME BOUNDS
# ==========================================
# tt_{d,i}: tram running time on link i (excludes dwell), fraction of C.
# Bounds derived as the more restrictive of:
#   (a) Physical bounds from speed limits:
#       TT_min = distance / v_max  (speed limit)
#       TT_max = distance / v_min  (minimum practical operating speed)
#       Speed limits: 40 km/h (11.1 m/s) south of Barry Dr (link 1)
#                     60 km/h (16.7 m/s) north of Barry Dr (links 2–5)
#       Minimum operating speed: 25 km/h (6.9 m/s) on link 1 (40 km/h zone)
#                                35 km/h (9.7 m/s) on links 2–5 (60 km/h zone)
#   (b) Proportional bounds from timetable-derived corridor running time:
#       Total running time (excluding dwell): 150–180s, derived from the
#       Transport Canberra published timetable (5-minute end-to-end journey,
#       minus ~30s for S1–I1 and I6–S4 approach segments, minus 2×20s dwell).
#       Distributed proportionally by link distance.
#
# Final bound: TT_min = max(physical, proportional) lower bound
#              TT_max = min(physical, proportional) upper bound
# Link 1 TT_max uses physical bound only — proportional allocation is too
# tight on the shortest link (153m) given rounding in timetable data.

distances    = {1: 153, 2: 305, 3: 303, 4: 459, 5: 645}   # metres
total_dist   = 1865                                          # metres, I1 to I6

TT_min_total = 150   # s, lower bound on corridor running time
TT_max_total = 180   # s, upper bound on corridor running time

v_max_ms = {1: 11.1, 2: 16.7, 3: 16.7, 4: 16.7, 5: 16.7}  # m/s
v_min_ms = {1:  6.9, 2:  9.7, 3:  9.7, 4:  9.7, 5:  9.7}  # m/s

tt_phys_min = {li: distances[li] / v_max_ms[li] / C for li in links}
tt_phys_max = {li: distances[li] / v_min_ms[li] / C for li in links}
tt_prop_min = {li: (distances[li] / total_dist) * TT_min_total / C for li in links}
tt_prop_max = {li: (distances[li] / total_dist) * TT_max_total / C for li in links}

TT_min = {li: max(tt_phys_min[li], tt_prop_min[li]) for li in links}
TT_max = {li: min(tt_phys_max[li], tt_prop_max[li]) for li in links}
TT_max[1] = tt_phys_max[1]   # relax link 1: proportional bound too tight

print("\n--- Tram travel time bounds (running time only, excludes dwell) ---")
for li in links:
    print(f"  L{li} ({distances[li]}m): "
          f"TT_min={TT_min[li]*C:.1f}s  TT_max={TT_max[li]*C:.1f}s")
print(f"  Corridor running time range: "
      f"{sum(TT_min[li]*C for li in links):.1f}s – "
      f"{sum(TT_max[li]*C for li in links):.1f}s")

# ==========================================
# TRAM DWELL TIME BOUNDS
# ==========================================
# dt_{d,i}: dwell time at station on link i, fraction of C.
# S2 (Elouera) is on link 3 (between I3 and I4).
# S3 (Ipima)   is on link 5 (between I5 and I6).
# Links 1, 2, 4 have no station → dwell = 0 (fixed).
#
# Dwell bounds: minimum 30s, maximum 45s.
# Derived from Transport Canberra timetable data (5-minute end-to-end
# schedule implies ~270s total, consistent with 30–45s dwells at two stops).
# Lower bound of 30s is consistent with GTFS scheduled stop times.
# Upper bound of 45s provides schedule recovery margin.
# Source: Transport Canberra GTFS timetable; Ji et al. (2018) use 30–90s.
DT_min = {1: 0/C, 2: 0/C, 3: 30/C, 4: 0/C, 5: 30/C}
DT_max = {1: 0/C, 2: 0/C, 3: 45/C, 4: 0/C, 5: 45/C}

# ==========================================
# OBJECTIVE FUNCTION PARAMETERS
# ==========================================
# omega: penalty weight for activating green extensions (Eq. 3).
# omega = 1.0: one cycle-unit of penalty per extension activation.
# This is the paper's Scenario 3 setting, which discourages green extensions
# while not prohibiting them if no feasible passive solution exists.
# Source: Ji et al. (2018), Section 3.
omega = 1.0

# Big-M: used in Eq. 25 logical constraints for green extension indicator p.
# Must be larger than the maximum possible value of |TC - tw|.
# Since TC ≤ 1 and tw ≥ 0, M = 50 (in cycle units, = 50C seconds) is
# sufficiently large without causing numerical instability.
M = 50.0

# ==========================================
# INITIALISE PROBLEM
# ==========================================
prob = pulp.LpProblem("Tram_Oriented_Passive_TSP_Northbourne", pulp.LpMinimize)

# ==========================================
# DECISION VARIABLES
# ==========================================
# Vehicle and tram bandwidths (fraction of C) — Eq. 3
b  = pulp.LpVariable.dicts("b",  directions, lowBound=0, upBound=1)
tb = pulp.LpVariable.dicts("tb", directions, lowBound=0, upBound=1)

# Time lag from right side of green to right edge of band (fraction of C)
# w: vehicle band lag; tw: tram band lag — Eq. 14, 18
tw = pulp.LpVariable.dicts("tw", (directions, intersections), lowBound=0, upBound=1)
w  = pulp.LpVariable.dicts("w",  (directions, intersections), lowBound=0, upBound=1)

# Tram running and dwell times per link (fraction of C) — Eq. 20, 21
tt = pulp.LpVariable.dicts("tt", (directions, links), lowBound=0)
dt = pulp.LpVariable.dicts("dt", (directions, links), lowBound=0)

# Initialised phase times for vehicles and trams (fraction of C) — Eq. 10–12
theta  = pulp.LpVariable.dicts("theta",  (directions, intersections),
                                lowBound=0, upBound=1)
ttheta = pulp.LpVariable.dicts("ttheta", (directions, intersections),
                                lowBound=0, upBound=1)

# Tram green time at each intersection (fraction of C) — Eq. 8
tg = pulp.LpVariable.dicts("tg", (directions, intersections), lowBound=0, upBound=1)

# Integer offset variables for vehicle (x) and tram (y) progression — Eq. 15, 19
x_var = pulp.LpVariable.dicts("x", (directions, links), cat='Integer')
y_var = pulp.LpVariable.dicts("y", (directions, links), cat='Integer')

# Binary phase sequence variables at each intersection — Eq. 4–7
# (alpha, beta, gamma) encode four valid phase patterns:
#   (0,1,1) Lead-Lag   (1,0,1) Lag-Lead
#   (0,0,0) Lead-Lead  (1,1,0) Lag-Lag
alpha = pulp.LpVariable.dicts("alpha", intersections, cat='Binary')
beta  = pulp.LpVariable.dicts("beta",  intersections, cat='Binary')
gamma = pulp.LpVariable.dicts("gamma", intersections, cat='Binary')

# Green extension indicator: p[d][i]=1 if extension required — Eq. 25
p = pulp.LpVariable.dicts("p", (directions, intersections), cat='Binary')

# Auxiliary variable for piecewise-linear approximation of quadratic
# term (1 + tb²/2 - tb) in the objective — Eq. 2
tb_cost = pulp.LpVariable.dicts("tb_cost", directions, lowBound=0)

# ==========================================
# OBJECTIVE FUNCTION (Equation 3)
# ==========================================
# Minimise: expected bidirectional tram travel time + green extension penalty.
# The quadratic term (1 + tb²/2 - tb) from Eq. 2 is approximated by a
# piecewise-linear convex lower envelope using tangent lines at 6 points.
# This linearisation is exact at the sample points and conservative elsewhere,
# consistent with the MILP formulation approach of Ji et al. (2018).
prob += (
    pulp.lpSum(tb_cost[d] for d in directions) +
    pulp.lpSum(tt[d][li] + dt[d][li] for d in directions for li in links) +
    pulp.lpSum(omega * p[d][i] for d in directions for i in intersections)
)

for d in directions:
    for sp in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        # Tangent line to (1 + tb²/2 - tb) at tb = sp:
        # slope = sp - 1,  intercept = 1 - sp²/2
        prob += tb_cost[d] >= (sp - 1.0) * tb[d] + (1.0 - 0.5 * sp**2)

# ==========================================
# CONSTRAINTS
# ==========================================

for i in intersections:

    # Eq. 4–7: Phase sequence feasibility constraints.
    # The four valid (alpha, beta, gamma) combinations encode the permissible
    # orderings of the outbound right-turn, inbound right-turn, and through
    # phases. These constraints exclude all invalid binary combinations.
    prob += alpha[i] + beta[i] + gamma[i] <= 2,  f"Eq4_I{i}"
    prob += alpha[i] - beta[i] + gamma[i] >= 0,  f"Eq5_I{i}"
    prob += alpha[i] + beta[i] - gamma[i] >= 0,  f"Eq6_I{i}"
    prob += alpha[i] - beta[i] - gamma[i] <= 0,  f"Eq7_I{i}"

    for d in directions:

        # Eq. 8: Tram green time.
        # When gamma=1 (lead-lag or lag-lead phase), the right-turn phase
        # overlaps with the tram movement window, reducing tram green by L.
        # When gamma=0 (lead-lead or lag-lag), tram green equals vehicle green.
        prob += tg[d][i] == G[d][i] - gamma[i] * L[d][i],  f"Eq8_{d}_I{i}"

        # Eq. 14: Vehicle band must fit within green window after queue clearance.
        # w: time from right edge of band to right side of green phase.
        # b: vehicle bandwidth. tau: queue clearance time.
        prob += w[d][i] + b[d] + tau[d][i] <= G[d][i],     f"Eq14_{d}_I{i}"

        # Eq. 18: Tram band must fit within tram green window.
        prob += tw[d][i] + tb[d] <= tg[d][i],              f"Eq18_{d}_I{i}"

        # Eq. 25: Green extension indicator logic.
        # If tw[d][i] > TC[i]: tram band clears safely, p=0 (no extension).
        # If tw[d][i] <= TC[i]: tram cannot clear safely, p=1 (extension needed).
        prob += M * (p[d][i] - 1) <= TC[i] - tw[d][i],     f"Eq25a_{d}_I{i}"
        prob += TC[i] - tw[d][i]  <= M * p[d][i],           f"Eq25b_{d}_I{i}"

    # Eq. 10: Relationship between outbound and inbound vehicle phase start times.
    # The offset between directions depends on which right-turn phases are
    # leading (alpha) or lagging (beta).
    prob += (theta['inbound'][i] ==
             theta['outbound'][i]
             + L['outbound'][i] * beta[i]
             - L['inbound'][i]  * alpha[i]),                 f"Eq10_I{i}"

    # Eq. 11: Relationship between vehicle and tram phase start times (outbound).
    # ttheta_out lags theta_out by half the right-turn phase duration,
    # scaled by the phase sequence pattern.
    prob += (ttheta['outbound'][i] ==
             theta['outbound'][i]
             + 0.5 * L['outbound'][i]
             * (-alpha[i] + beta[i] + gamma[i])),            f"Eq11_I{i}"

    # Eq. 12: Tram initialised phase times are equal in both directions.
    # This reflects the symmetric tram signal structure on the median lane.
    prob += ttheta['outbound'][i] == ttheta['inbound'][i],   f"Eq12_I{i}"

# Eq. 16: Vehicle bandwidth minimum.
# Signal resynchronisation must preserve at least eta * B of vehicle bandwidth,
# ensuring tram priority does not degrade general traffic progression.
# eta = 1.0: full bandwidth preservation (paper's Scenario 3).
for d in directions:
    prob += b[d] >= eta[d] * B[d],  f"Eq16_{d}"

# --- Outbound progression: I1 → I2 → I3 → I4 → I5 → I6 ---
for i in [1, 2, 3, 4, 5]:
    li     = i
    i_next = i + 1

    # Eq. 15: Vehicle progression linkage between adjacent intersections.
    # Connects the phase offset (theta), vehicle band lag (w), and free-flow
    # travel time (VT) across the link. tau is indexed at the DOWNSTREAM
    # intersection, representing queue clearance at the arrival end of the link.
    # x_var is an integer cycle-wrap variable absorbing modular arithmetic.
    prob += (
        theta['outbound'][i]      + G['outbound'][i]      - w['outbound'][i]
        + VT['outbound'][li]      - tau['outbound'][i_next]
        == theta['outbound'][i_next] + G['outbound'][i_next]
           - w['outbound'][i_next]   + x_var['outbound'][li]
    ),  f"Eq15_out_L{li}"

    # Eq. 19: Tram progression linkage between adjacent intersections.
    # Analogous to Eq. 15 but uses tram phase times (ttheta), tram green (tg),
    # tram band lag (tw), running time (tt), and dwell time (dt).
    prob += (
        ttheta['outbound'][i]     + tg['outbound'][i]     - tw['outbound'][i]
        + tt['outbound'][li]      + dt['outbound'][li]
        == ttheta['outbound'][i_next] + tg['outbound'][i_next]
           - tw['outbound'][i_next]   + y_var['outbound'][li]
    ),  f"Eq19_out_L{li}"

    # Eq. 20: Tram running time bounds on link li.
    prob += tt['outbound'][li] >= TT_min[li],  f"Eq20a_out_L{li}"
    prob += tt['outbound'][li] <= TT_max[li],  f"Eq20b_out_L{li}"

    # Eq. 21: Tram dwell time bounds on link li.
    # Zero dwell on links without a station (links 1, 2, 4).
    prob += dt['outbound'][li] >= DT_min[li],  f"Eq21a_out_L{li}"
    prob += dt['outbound'][li] <= DT_max[li],  f"Eq21b_out_L{li}"

# --- Inbound progression: I6 → I5 → I4 → I3 → I2 → I1 ---
# i_next is the downstream intersection in the inbound direction
# (i.e., the intersection with the lower index number).
for i, i_next, li in [(6,5,5), (5,4,4), (4,3,3), (3,2,2), (2,1,1)]:

    # Eq. 15 (inbound)
    prob += (
        theta['inbound'][i]       + G['inbound'][i]       - w['inbound'][i]
        + VT['inbound'][li]       - tau['inbound'][i_next]
        == theta['inbound'][i_next] + G['inbound'][i_next]
           - w['inbound'][i_next]   + x_var['inbound'][li]
    ),  f"Eq15_in_L{li}"

    # Eq. 19 (inbound)
    prob += (
        ttheta['inbound'][i]      + tg['inbound'][i]      - tw['inbound'][i]
        + tt['inbound'][li]       + dt['inbound'][li]
        == ttheta['inbound'][i_next] + tg['inbound'][i_next]
           - tw['inbound'][i_next]   + y_var['inbound'][li]
    ),  f"Eq19_in_L{li}"

    # Eq. 20 (inbound)
    prob += tt['inbound'][li] >= TT_min[li],  f"Eq20a_in_L{li}"
    prob += tt['inbound'][li] <= TT_max[li],  f"Eq20b_in_L{li}"

    # Eq. 21 (inbound)
    prob += dt['inbound'][li] >= DT_min[li],  f"Eq21a_in_L{li}"
    prob += dt['inbound'][li] <= DT_max[li],  f"Eq21b_in_L{li}"

# Eq. 22: Outbound tram band initialises at green onset at I1.
# Trams departing S1 (Alinga) should enter the corridor immediately when
# the green phase begins at I1 (Bunda St), minimising waiting time.
# Source: Ji et al. (2018), Eq. 22.
prob += (tw['outbound'][1] + tb['outbound'] == tg['outbound'][1],
         "Eq22_outbound")

# Eq. 23: Inbound tram band initialises at green onset at I6.
# Analogous to Eq. 22 for trams departing S4 (Macarthur) inbound.
prob += (tw['inbound'][6] + tb['inbound'] == tg['inbound'][6],
         "Eq23_inbound")

# Symmetry-breaking constraint: fix outbound phase reference at I1 to zero.
# This eliminates rotational degeneracy in the phase time variables without
# restricting the feasible set, and improves solver convergence.
prob += theta['outbound'][1] == 0,  "SymBreak"

# ==========================================
# SOLVE
# ==========================================
print("\nSolving...")
status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
print(f"Solver status: {pulp.LpStatus[status]}")

if pulp.LpStatus[status] == 'Optimal':
    print(f"Objective value: {pulp.value(prob.objective):.4f}")

    print("\n--- Tram bandwidths ---")
    for d in directions:
        print(f"  tb[{d}] = {tb[d].varValue * C:.2f}s")

    print("\n--- Vehicle bandwidths ---")
    for d in directions:
        print(f"  b[{d}] = {b[d].varValue * C:.2f}s")

    print("\n--- Phase sequences ---")
    patterns = {(0,1,1): 'Lead-Lag',  (1,0,1): 'Lag-Lead',
                (0,0,0): 'Lead-Lead', (1,1,0): 'Lag-Lag'}
    names    = {1: 'Bunda St',     2: 'Barry Dr',      3: 'Elouera St',
                4: 'Girrahween St', 5: 'Ipima St',     6: 'Macarthur Ave'}
    for i in intersections:
        a  = int(round(alpha[i].varValue))
        bv = int(round(beta[i].varValue))
        g  = int(round(gamma[i].varValue))
        print(f"  I{i} ({names[i]}): α={a} β={bv} γ={g} "
              f"→ {patterns.get((a,bv,g), 'unknown')}")

    print("\n--- Tram travel and dwell times per link ---")
    for d in directions:
        total = 0
        for li in links:
            tts = tt[d][li].varValue * C
            dts = dt[d][li].varValue * C
            total += tts + dts
            print(f"  {d} L{li}: tt={tts:.1f}s  dt={dts:.1f}s  "
                  f"subtotal={tts+dts:.1f}s")
        print(f"  {d} corridor total (running + dwell): {total:.1f}s")

    print("\n--- Green extensions required ---")
    any_ext = False
    for d in directions:
        for i in intersections:
            if int(round(p[d][i].varValue)):
                print(f"  p[{d}][I{i}] = 1  ← green extension required")
                any_ext = True
    if not any_ext:
        print("  None — tram clears all intersections without extensions")

    bttt = sum((tt[d][li].varValue + dt[d][li].varValue) * C
               for d in directions for li in links)
    print(f"\n--- Bidirectional tram travel time (BTTT) ---")
    print(f"  BTTT = {bttt:.1f}s  ({bttt/60:.2f} min)")

else:
    print("\nNot optimal. Constraint violations:")
    for name, c in prob.constraints.items():
        slack = pulp.value(c)
        if slack is not None and slack < -1e-6:
            print(f"  VIOLATED: {name}  slack={slack:.4f} "
                  f"(={slack*C:.2f}s)")