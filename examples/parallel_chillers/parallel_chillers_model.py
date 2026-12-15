"""Nonlinear parallel-chiller model and multiple-shooting OCP, Eqs. (1)–(4).

J. Boldocky, C. Faulkner, E. Michael, M. Gulan, A. Tuor, and J. Drgona,
Data Center Chiller Plant Optimization via Mixed-Integer Nonlinear
Differentiable Predictive Control, 2026. https://arxiv.org/pdf/2603.28323v1
Parameters and bounds: paper Table 1; actuator conventions: pnnl/MI-DPC.
Demand data: chiller_staging_with_ramp_limits/results/{RBC,MIDPC}/data_N15_Ts_180_M_3.pt.
Controls optionally use active mass flow a=v*m instead of the paper's mass flow m.
Model implementation and data: https://github.com/pnnl/MI-DPC

Besides the CasADi/IPOPT multiple-shooting MINLP (``build_problem``), ChillerModel and
ChillerProblem also describe the same model and OCP for acados:

    model = ChillerModel(config).acados_model()    # AcadosModel
    ocp = build_problem(config, N).acados_ocp()    # AcadosOcp

In the acados description the switches v are the last M entries of the control vector
(``ChillerProblem.acados_binary_indices``), declared binary via ``ocp.constraints.idxbinu``;
they are handled by ``AcadosMixedIntegerOcpSolver`` (branch and bound in the QP solver DAQP).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import warnings

import casadi as ca
import numpy as np

SEED = 210
FILTER = np.array([0.45, 0.20, 0.15, 0.10, 0.05, 0.05])
COP_COEFFICIENTS = (1.0, 19.33, -18.33)  # Eq. (3b), Table 1.
INITIAL_TEMPERATURE = 8.0
NOMINAL_FLOW = 10.0
NOMINAL_LOAD = 150.0  # Used only to roll out the initial guess.


@dataclass(frozen=True)
class ChillerConfig:
    M: int = 3
    dt: float = 180.0
    with_ramp_limits: bool = False
    permanent_on_unit: int | None = 0
    #tracking_weight: float = 0.001
    #switching_weight: float = 20.0
    tracking_weight: float = 0.01
    switching_weight: float = 200.0
    cp: float = 4.184
    eta_r: float = 0.75
    eta_s: float = 0.7
    C_r: float = 29288.0
    C_i: float = 14644.0
    rho: float = 10.0
    capacity: float = 500.0
    gamma: float = 9.62e-4
    temperature_min: float = 8.0
    return_max: float = 40.0
    flow_min: float = 5.0
    ramp_fraction: float = 0.08
    N_int_ocp: int = 1
    N_int_sim: int = 1
    # True substitutes a=v*m; False retains mass-flow controls in Eqs. (1), (3c), and (4e).
    use_active_flow: bool = True
    flow_max: float = 20.0
    temperature_max: float = 12.0
    # Lift cooling at shooting nodes and RK4 stages using defining equalities, Eq. (1a).
    lift_Q_expression: bool = False

    # Validate the chiller count, sampling time, RK4 substeps, and fixed-on unit.
    def __post_init__(self):
        if self.M < 1 or self.dt <= 0:
            raise ValueError("M and dt must be positive.")
        for value in (self.N_int_ocp, self.N_int_sim):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError("N_int_ocp and N_int_sim must be positive integers.")
        if self.permanent_on_unit is not None and not 0 <= self.permanent_on_unit < self.M:
            raise ValueError("permanent_on_unit must be None or a valid unit index.")

    # Count the return temperature and all supply temperatures.
    @property
    def n_thermal(self):
        return self.M + 1

    # Include previous-cooling memory states when ramp limits are enabled.
    @property
    def n_x(self):
        return self.n_thermal + (self.M if self.with_ramp_limits else 0)

    # Initialize all temperatures to 8 degrees C and cooling memory to zero.
    def initial_state(self):
        return np.r_[np.full(self.n_thermal, INITIAL_TEMPERATURE), np.zeros(self.n_x - self.n_thermal)]

    # Start with the permanently-on unit, or the first unit, switched on.
    def initial_switches(self):
        value = np.zeros(self.M)
        value[self.permanent_on_unit or 0] = 1.0
        return value


# Apply the causal FIR load filter with zero prehistory.
def filtered_demand(raw: np.ndarray) -> np.ndarray:
    return np.convolve(np.asarray(raw, dtype=float), FILTER, mode="full")[:len(raw)]  # Eq. (2).


# Repeat, scale by chiller count, and resample the recorded raw and filtered demand.
def demand_record(config: ChillerConfig, count: int) -> tuple[np.ndarray, np.ndarray]:
    if count < 1:
        raise ValueError("Demand record must contain at least one sample.")
    reference = np.loadtxt(Path(__file__).with_name("demand.csv"), delimiter=",", skiprows=1)
    source_dt = reference[1, 0] - reference[0, 0]
    time = np.arange(count) * config.dt
    source_count = int(np.ceil(time[-1] / source_dt)) + 1
    source_time = np.arange(source_count) * source_dt
    raw = np.tile(reference[:, 1], int(np.ceil(source_count / len(reference))))[:source_count]
    raw = raw * config.M / 3.0
    # Preserve the physical FIR delays on the source grid when MPC sampling changes.
    filtered = filtered_demand(raw)
    indices = np.searchsorted(source_time, time, side="right") - 1
    return raw[indices], filtered[indices]


class ChillerModel:
    # Build symbolic cooling, power, and RK4 functions for prediction and simulation.
    def __init__(self, config: ChillerConfig):
        self.config = c = config
        x = ca.MX.sym("x", c.n_x)
        u = ca.MX.sym("u", 2 * c.M)
        v = ca.MX.sym("v", c.M)
        load = ca.MX.sym("filtered_load")
        # Build per-unit cooling and power outputs with optional plant ramp clipping.
        def output_function(clip, cooling=None):
            q = self.cooling_expression(x, u, v, clip=clip) if cooling is None else cooling
            plr = q / c.capacity  # Eq. (3b): part-load ratio.
            a0, a1, a2 = COP_COEFFICIENTS
            cop = a0 + a1 * plr + a2 * plr**2  # Eq. (3b), coefficients from Table 1.
            # COP is >=1 on the hard feasible interval; extend outside it for NLP trials.
            chiller = q / ca.fmax(cop, 0.5) + c.rho * v  # Eq. (3a), with the numerical COP floor above.
            pump = c.gamma * self.active_flow(u, v)**3  # Eq. (3c): gamma*(v*m)^3 = gamma*a^3.
            inputs = [x, u, v] if cooling is None else [cooling, u, v]
            return ca.Function("chiller_outputs", inputs, [q, chiller, pump])
        self.outputs = output_function(True)
        self.prediction_outputs = output_function(False)
        q_hold = ca.MX.sym("q_hold", c.M)
        thermal_rhs = ca.vertcat(
            (load - ca.sum1(q_hold)) / c.C_r,  # Eq. (1b).
            -c.eta_s * c.cp * self.active_flow(u, v) * (x[1:c.n_thermal] - u[c.M:]) / c.C_i,  # Eq. (1c).
        )
        self.rhs = ca.Function("chiller_rhs", [x, u, v, load, q_hold], [thermal_rhs])

        # Build a one-interval RK4 map with the selected clipping and substep count.
        def integration_function(clip, substeps):
            next_state, _ = self.integration_expression(x, u, v, load, substeps, clip=clip)
            return ca.Function("chiller_rk4", [x, u, v, load], [next_state])
        self.integrator = integration_function(True, c.N_int_sim)
        self.prediction_integrator = integration_function(False, c.N_int_ocp)
        if c.lift_Q_expression:
            self.lifted_outputs = output_function(False, ca.MX.sym("cooling", c.M))
            cooling_stages = []

            # Collect the original cooling evaluations for consistent auxiliary initial guesses.
            def collect_cooling(expression):
                cooling_stages.append(expression)
                return expression

            self.integration_expression(x, u, v, load, c.N_int_ocp, clip=False, cooling_lift=collect_cooling)
            self.prediction_cooling = ca.Function("chiller_cooling_stages", [x, u, v, load],
                                                  [ca.horzcat(*cooling_stages)])

    # Build RK4 expressions, optionally replacing each cooling evaluation by an auxiliary.
    def integration_expression(self, x, u, v, load, substeps, *, clip=False, cooling_lift=None):
        c = self.config
        q = self.cooling_expression(x, u, v, clip=clip)
        if cooling_lift is not None:
            q = cooling_lift(q)
        first_stage = True  # The first RK4 cooling value is also the shooting-node value.

        # Evaluate thermal derivatives, holding cooling fixed only in ramp mode.
        def rhs(thermal):
            nonlocal first_stage
            state = ca.vertcat(thermal, x[c.n_thermal:])
            if c.with_ramp_limits or (cooling_lift is not None and first_stage):
                delivered = q
            else:
                delivered = self.cooling_expression(state, u, v)
                if cooling_lift is not None:
                    delivered = cooling_lift(delivered)
            first_stage = False
            return self.rhs(state, u, v, load, delivered)

        t = x[:c.n_thermal]
        h = c.dt / substeps
        for _ in range(substeps):
            k1 = rhs(t)
            k2 = rhs(t + h * k1 / 2)
            k3 = rhs(t + h * k2 / 2)
            k4 = rhs(t + h * k3)
            t = t + h * (k1 + 2*k2 + 2*k3 + k4) / 6  # Eq. (4b): RK4 of Eqs. (1b)-(1c).
        next_state = ca.vertcat(t, q) if c.with_ramp_limits else t
        return next_state, q

    # Return actual flow from either active-flow or original mass-flow controls.
    def active_flow(self, continuous, switches):
        flow = continuous[:self.config.M]
        # Substitute a=m*v: controls store a when enabled; otherwise compute m*v in Eqs. (1), (3c).
        return flow if self.config.use_active_flow else flow * switches

    # Compute cooling, optionally applying plant capacity and ramp saturation.
    def cooling_expression(self, x, u, v, clip=True):
        c = self.config
        requested = c.eta_r * c.cp * self.active_flow(u, v) * (x[0] - x[1:c.n_thermal])  # Eq. (1a).
        if not c.with_ramp_limits or not clip:
            return requested
        requested = ca.fmin(ca.fmax(requested, 0), c.capacity)  # Eqs. (1a), (4g): plant saturation only.
        previous = x[c.n_thermal:]
        change = c.ramp_fraction * c.capacity  # Sec. 4.3: source ramp increment per sampling interval.
        return ca.fmax(ca.fmin(requested, previous + change), previous - change)

    # Advance the simulated plant by one control interval.
    def step(self, state, continuous, switches, load):
        return np.asarray(self.integrator(state, continuous, switches, load)).reshape(-1)

    # Return simulated cooling, chiller power, and pump power for each unit.
    def evaluate(self, state, continuous, switches):
        return tuple(np.asarray(a).reshape(-1) for a in self.outputs(state, continuous, switches))

    # Share the stage objective between symbolic optimization and numerical recording.
    def cost_expression(self, outputs, switches, raw, previous):
        q, chiller, pump = outputs
        c = self.config
        return (ca.sum1(chiller + pump) + c.tracking_weight * (ca.sum1(q)-raw)**2
                + c.switching_weight * ca.sumsqr(switches-previous))  # Eq. (4a), using applied switch history.

    # Sum electrical power, demand-tracking penalty, and switch-change penalty.
    def stage_cost(self, state, continuous, switches, raw, previous, *, outputs=None):
        if outputs is None:
            outputs = self.evaluate(state, continuous, switches)
        return float(self.cost_expression(outputs, switches, raw, previous))

    # Describe one shooting interval of the OCP as an acados model (discrete RK4 dynamics).
    def acados_model(self, name: str = "chiller"):
        """Return the stage model of Eqs. (1)-(4) as an ``AcadosModel``.

        Layout (all symbolic quantities are CasADi SX, as preferred by acados):

        * ``x = [x_phys (n_x), v_prev (M)]``: the physical state of the CasADi model, i.e.
          return/supply temperatures (+ previous-cooling memory with ramp limits), augmented
          by the previously applied switches so that the switching penalty of Eq. (4a)
          becomes a stage cost, ``v_prev_{k+1} = v_k``. The initial ``v_prev`` is the applied
          switch history that the CasADi problem passes through its parameter vector.
        * ``u = [flow (M), T_set (M), v (M)]``: continuous controls as in the CasADi model
          (active flow ``a=v*m`` or mass flow ``m``, per ``use_active_flow``) followed by the
          switches, which are *relaxed* here (acados has no integer variables).
        * ``p = [raw_demand, filtered_load]`` per stage (Eq. (2) forecasts).
        * ``disc_dyn_expr``: the same unclipped RK4 map as ``prediction_integrator`` (Eq. (4b),
          ``N_int_ocp`` substeps). Use ``integrator_type="DISCRETE"``.
        * ``cost_expr_ext_cost``: stage cost of Eq. (4a) (EXTERNAL cost); no terminal cost.
        * ``con_h_expr``: ``q/capacity`` (Eqs. (1a), (4g)) and, with ramp limits,
          ``(q - q_prev)/capacity`` (Sec. 4.3); bounds are set in ``ChillerProblem.acados_ocp``.
        """
        from acados_template import AcadosModel
        c = self.config
        x = ca.SX.sym("x", c.n_x)
        v_prev = ca.SX.sym("v_prev", c.M)
        u = ca.SX.sym("u", 2 * c.M)
        v = ca.SX.sym("v", c.M)
        p = ca.SX.sym("p", 2)
        raw, load = p[0], p[1]
        # The existing MX Functions evaluate on SX arguments and are inlined, so the acados
        # description is guaranteed to use exactly the same equations as the CasADi one.
        outputs = self.prediction_outputs(x, u, v)
        q = outputs[0]
        next_x = self.prediction_integrator(x, u, v, load)  # Eq. (4b).
        h = [q / c.capacity]  # Eqs. (1a), (4g).
        if c.with_ramp_limits:
            h.append((q - x[c.n_thermal:]) / c.capacity)  # Sec. 4.3: source ramp bound.

        model = AcadosModel()
        model.name = name
        model.x = ca.vertcat(x, v_prev)
        model.u = ca.vertcat(u, v)
        model.p = p
        model.disc_dyn_expr = ca.vertcat(next_x, v)  # Eq. (4b); v_prev+ = v.
        model.cost_expr_ext_cost = self.cost_expression(outputs, v, raw, v_prev)  # Eq. (4a).
        model.cost_expr_ext_cost_0 = model.cost_expr_ext_cost  # Initial stage: same cost.
        model.cost_expr_ext_cost_e = ca.SX(0)  # Eq. (4a) has no terminal term.
        model.con_h_expr = ca.vertcat(*h)
        model.con_h_expr_0 = model.con_h_expr  # Initial stage has its own (looser) bounds.
        thermal = ["T_return"] + [f"T_supply_{i}" for i in range(c.M)]
        memory = [f"q_prev_{i}" for i in range(c.n_x - c.n_thermal)]
        model.x_labels = thermal + memory + [f"v_prev_{i}" for i in range(c.M)]
        model.u_labels = ([f"flow_{i}" for i in range(c.M)] + [f"T_set_{i}" for i in range(c.M)]
                          + [f"v_{i}" for i in range(c.M)])
        model.p_labels = ["raw_demand", "filtered_load"]
        return model


@dataclass
class ChillerProblem:
    model: ChillerModel
    N: int
    nlp: dict[str, Any]
    discrete: list[bool]
    x0: ca.DM
    lbx: ca.DM
    ubx: ca.DM
    lbg: ca.DM
    ubg: ca.DM
    state_indices: list[list[int]]
    continuous_control_indices: list[list[int]]
    binary_indices: list[list[int]]
    binary_intervals: list[int]
    cooling_indices: list[list[int]] = field(default_factory=list)

    # Include algebraic cooling in trajectory shifting without adding physical actuators.
    @property
    def warm_start_control_indices(self):
        if not self.cooling_indices:
            return self.continuous_control_indices
        return [u+q for u, q in zip(self.continuous_control_indices, self.cooling_indices)]

    # Pack raw demand, filtered load forecasts, and previously applied switches.
    def parameters(self, raw, filtered, previous):
        if len(raw) != self.N or len(filtered) != self.N:
            raise ValueError("Each demand forecast must have N samples.")
        return ca.DM(np.r_[raw, filtered, previous])

    # Fix the measured initial state and adjust first-interval bounds for negative cooling.
    def bounds(self, state, cooling_tolerance=0.0):
        if not np.isfinite(cooling_tolerance) or cooling_tolerance < 0:
            raise ValueError("cooling_tolerance must be finite and nonnegative.")
        lower, upper = ca.DM(self.lbx), ca.DM(self.ubx)
        lower[self.state_indices[0]] = state  # Eq. (4j): fix the measured initial state through bounds.
        upper[self.state_indices[0]] = state
        c = self.model.config
        temperatures = np.asarray(state)[:c.n_thermal]
        for i, difference in enumerate(temperatures[0]-temperatures[1:]):
            if difference < 0:
                max_flow = cooling_tolerance / (-c.eta_r * c.cp * difference)
                flow_index = self.continuous_control_indices[0][i]
                switch_index = self.binary_indices[0][i]
                if c.use_active_flow or max_flow >= c.flow_min:
                    upper[flow_index] = min(float(upper[flow_index]), max_flow)
                if max_flow < c.flow_min:
                    if float(lower[switch_index]) > 0:
                        raise RuntimeError("A permanently-on unit has negative initial cooling beyond tolerance.")
                    upper[switch_index] = 0.0
                if c.with_ramp_limits:
                    # Keep the first memory update consistent with the accepted cooling tolerance.
                    memory_index = self.state_indices[1][c.n_thermal+i]
                    flow_limit = float(upper[flow_index])
                    if not c.use_active_flow:
                        flow_limit *= float(upper[switch_index])
                    lower[memory_index] = c.eta_r*c.cp*flow_limit*difference
        return lower, upper

    # ------------------------------------------------------------------------------------
    # acados description of the same OCP.
    # ------------------------------------------------------------------------------------

    # Indices of the (relaxed) switches v inside the acados control vector u = [flow, T_set, v].
    @property
    def acados_binary_indices(self):
        M = self.model.config.M
        return list(range(2*M, 3*M))

    # Describe Eq. (4) as an AcadosOcp with relaxed switches.
    def acados_ocp(self, name: str = "chiller", soft_penalty: float | None = None, **solver_options):
        """Return the OCP of Eq. (4) as an ``AcadosOcp``.

        Differences to the CasADi/IPOPT problem, all inherent to acados:

        * Single shooting nodes are acados' own; the multiple-shooting continuity Eq. (4b)
          is the ``DISCRETE`` dynamics of ``ChillerModel.acados_model``. ``lift_Q_expression``
          is therefore ignored (it does not change the feasible set, only the NLP structure).
        * Integrality, Eq. (4i): the switches are controls in ``[v_min, 1]``
          (``acados_binary_indices``) declared binary via ``constraints.idxbinu``. This requires
          the QP solver ``PARTIAL_CONDENSING_DAQP`` and ``AcadosMixedIntegerOcpSolver``, which
          enforces them by branch and bound in the QP (a plain ``AcadosOcpSolver`` also does,
          in every SQP iteration).
        * Measurement-dependent data is not part of the OCP object. Per solve, set the initial
          state, parameters and first-interval bounds with ``acados_update(solver, ...)``.
        * The switching penalty of Eq. (4a) uses the augmented state ``v_prev``.
        * Cost scaling is set to 1 (acados otherwise multiplies stage costs by the step size)
          so that objective values match the CasADi problem.

        ``soft_penalty`` (default None = hard constraints, as in the CasADi problem) adds
        elastic slacks with that linear penalty to the nonlinear path constraints (cooling
        capacity/ramp) and the state bounds. This keeps the SQP's QPs feasible when starting
        far from a feasible trajectory (cold start). It is only an aid: it is not guaranteed
        to converge, the result can be slightly infeasible for the hard problem (check the
        violations), and very large penalties can make the QPs ill-conditioned. Prefer warm
        starts from the shifted previous solution.

        ``solver_options`` override attributes of ``ocp.solver_options``, e.g.
        ``acados_ocp(nlp_solver_max_iter=200, globalization="MERIT_BACKTRACKING")``.
        """
        from acados_template import AcadosOcp, ACADOS_INFTY
        c, N, M, n_x = self.model.config, self.N, self.model.config.M, self.model.config.n_x
        inf = ACADOS_INFTY
        ocp = AcadosOcp()
        ocp.model = self.model.acados_model(name)
        nx, nu = n_x + M, 3*M
        ocp.parameter_values = np.zeros(2)

        # Cost: external stage cost of Eq. (4a), no terminal cost.
        ocp.cost.cost_type = "EXTERNAL"
        ocp.cost.cost_type_0 = "EXTERNAL"
        ocp.cost.cost_type_e = "EXTERNAL"

        # Box bounds, taken from the CasADi problem so that both descriptions stay consistent.
        lower, upper = (np.asarray(a, dtype=float).reshape(-1) for a in (self.lbx, self.ubx))
        cont, binary = self.continuous_control_indices[0], self.binary_indices[0]
        ocp.constraints.idxbu = np.arange(nu)  # Eqs. (4e), (4i), (7g).
        ocp.constraints.idxbinu = np.asarray(self.acados_binary_indices)  # Eq. (4i): v binary.
        ocp.constraints.lbu = np.r_[lower[cont], lower[binary]]
        ocp.constraints.ubu = np.r_[upper[cont], upper[binary]]
        ocp.constraints.idxbx = np.arange(n_x)  # Eq. (4f): states X1..X_{N-1}.
        ocp.constraints.lbx = lower[self.state_indices[1]]
        ocp.constraints.ubx = upper[self.state_indices[1]]
        ocp.constraints.idxbx_e = np.arange(n_x)
        ocp.constraints.lbx_e = lower[self.state_indices[N]]
        ocp.constraints.ubx_e = upper[self.state_indices[N]]
        ocp.constraints.x0 = np.r_[lower[self.state_indices[0]], c.initial_switches()]  # Eq. (4j).

        # Linear path constraints on controls: Eq. (4d) and, with active flow, Eq. (4e).
        rows = 1 + (2*M if c.use_active_flow else 0)
        C, D = np.zeros((rows, nx)), np.zeros((rows, nu))
        lg, ug = np.zeros(rows), np.zeros(rows)
        D[0, 2*M:] = 1.0  # Eq. (4d): sum(v) >= 1.
        lg[0], ug[0] = 1.0, inf
        if c.use_active_flow:
            for i in range(M):
                D[1+i, [i, 2*M+i]] = [1.0, -c.flow_min]  # a_i - flow_min*v_i >= 0.
                lg[1+i], ug[1+i] = 0.0, inf
                D[1+M+i, [i, 2*M+i]] = [1.0, -c.flow_max]  # a_i - flow_max*v_i <= 0.
                lg[1+M+i], ug[1+M+i] = -inf, 0.0
        ocp.constraints.C, ocp.constraints.D = C, D
        ocp.constraints.lg, ocp.constraints.ug = lg, ug

        # Nonlinear path constraints: capacity/nonnegative cooling (4g) and ramp bound.
        lh, uh = np.zeros(M), np.ones(M)
        if c.with_ramp_limits:
            lh, uh = np.r_[lh, np.full(M, -c.ramp_fraction)], np.r_[uh, np.full(M, c.ramp_fraction)]
        ocp.constraints.lh, ocp.constraints.uh = lh, uh
        # At k=0 the state is fixed; nonnegative cooling is enforced through the switch/flow
        # bounds of acados_bounds(), as in bounds() (no lower bound on q_0 here).
        lh_0 = lh.copy()
        lh_0[:M] = -inf
        ocp.constraints.lh_0, ocp.constraints.uh_0 = lh_0, uh.copy()

        if soft_penalty is not None:
            if not np.isfinite(soft_penalty) or soft_penalty <= 0:
                raise ValueError("soft_penalty must be positive and finite.")
            cost, con = ocp.cost, ocp.constraints
            nh = len(lh)
            ramp_rows = np.arange(M, nh)  # Stage 0: only two-sided ramp rows are softened.
            con.idxsh, con.idxsh_0 = np.arange(nh), ramp_rows
            con.idxsbx, con.idxsbx_e = np.arange(n_x), np.arange(n_x)
            for suffix, count in (("", nh + n_x), ("_0", len(ramp_rows)), ("_e", n_x)):
                for field_name, value in (("zl", soft_penalty), ("zu", soft_penalty),
                                          ("Zl", 1e-2), ("Zu", 1e-2)):
                    setattr(cost, field_name + suffix, np.full(count, value))

        # Solver options: SQP with exact Hessian and the discrete RK4 map; DAQP for the binaries.
        opts = ocp.solver_options
        opts.N_horizon = N
        opts.tf = N * c.dt
        opts.integrator_type = "DISCRETE"
        opts.nlp_solver_type = "SQP"
        opts.hessian_approx = "EXACT"
        opts.qp_solver = "PARTIAL_CONDENSING_DAQP"  # Required for binary controls.
        opts.regularize_method = "PROJECT"  # Exact Hessian of the COP cost can be indefinite.
        opts.reg_adaptive_eps = True
        opts.nlp_solver_tol_stat = 1e-4  # Cost is O(1e3); setpoints of idle units are flat directions.
        opts.nlp_solver_tol_eq = 1e-5
        opts.nlp_solver_tol_ineq = 1e-5
        opts.nlp_solver_tol_comp = 1e-5
        opts.qp_solver_abs_subopt = 1e-3  # Branch-and-bound gaps of DAQP.
        opts.qp_solver_rel_subopt = 1e-6
        opts.qp_solver_iter_max = 500
        opts.cost_scaling = np.ones(N + 1)
        opts.nlp_solver_max_iter = 100
        for key, value in solver_options.items():
            if not hasattr(opts, key):
                raise AttributeError(f"Unknown acados solver option: {key}")
            setattr(opts, key, value)
        return ocp

    # Pack the measured state and the previously applied switches into the acados x0.
    def acados_initial_state(self, state, previous):
        c = self.model.config
        state, previous = (np.asarray(a, dtype=float).reshape(-1) for a in (state, previous))
        if len(state) != c.n_x or len(previous) != c.M:
            raise ValueError("state must have n_x entries and previous must have M entries.")
        return np.r_[state, previous]

    # Stack per-stage acados parameters [raw, filtered]; stage N carries no cost and repeats the last row.
    def acados_parameters(self, raw, filtered):
        if len(raw) != self.N or len(filtered) != self.N:
            raise ValueError("Each demand forecast must have N samples.")
        p = np.column_stack([np.asarray(raw, dtype=float), np.asarray(filtered, dtype=float)])
        return np.vstack([p, p[-1:]])

    # First-interval control bounds and first-node memory bounds of bounds(), in acados layout.
    def acados_bounds(self, state, cooling_tolerance=0.0):
        lower, upper = (np.asarray(a, dtype=float).reshape(-1) for a in self.bounds(state, cooling_tolerance))
        cont, binary = self.continuous_control_indices[0], self.binary_indices[0]
        n_x = self.model.config.n_x
        return {"lbu_0": np.r_[lower[cont], lower[binary]], "ubu_0": np.r_[upper[cont], upper[binary]],
                "lbx_1": lower[self.state_indices[1]][:n_x], "ubx_1": upper[self.state_indices[1]][:n_x]}

    # Set measured state, switch history, forecasts and first-interval bounds on an AcadosOcpSolver.
    def acados_update(self, solver, state, previous, raw, filtered, cooling_tolerance=0.0):
        x0 = self.acados_initial_state(state, previous)
        solver.set(0, "lbx", x0)  # Eq. (4j).
        solver.set(0, "ubx", x0)
        for k, p in enumerate(self.acados_parameters(raw, filtered)):
            solver.set(k, "p", p)
        b = self.acados_bounds(state, cooling_tolerance)
        solver.set(0, "lbu", b["lbu_0"])
        solver.set(0, "ubu", b["ubu_0"])
        solver.set(1, "lbx", b["lbx_1"])
        solver.set(1, "ubx", b["ubx_1"])
        return x0

    # A CasADi decision vector (default: the nominal guess x0) as (N+1, nx) states and (N, nu)
    # controls for acados; previous switches default to the initial switches.
    def acados_initial_guess(self, decision=None, previous=None):
        c = self.model.config
        w = np.asarray(self.x0 if decision is None else decision, dtype=float).reshape(-1)
        first = c.initial_switches() if previous is None else np.asarray(previous, dtype=float).reshape(-1)
        previous = [first] + [w[idx] for idx in self.binary_indices]
        xs = np.array([np.r_[w[idx], previous[k]] for k, idx in enumerate(self.state_indices)])
        us = np.array([np.r_[w[u], w[v]] for u, v in zip(self.continuous_control_indices, self.binary_indices)])
        return xs, us

    # Map an acados trajectory back to a CasADi decision vector (e.g. for applied_control()).
    def acados_decision(self, xs, us):
        """Entries not present in acados (lifted cooling variables) keep their initial guess."""
        w = np.asarray(self.x0, dtype=float).reshape(-1).copy()
        n_x, M = self.model.config.n_x, self.model.config.M
        for k, idx in enumerate(self.state_indices):
            w[idx] = np.asarray(xs[k], dtype=float)[:n_x]
        for k in range(self.N):
            w[self.continuous_control_indices[k]] = np.asarray(us[k], dtype=float)[:2*M]
            w[self.binary_indices[k]] = np.asarray(us[k], dtype=float)[2*M:]
        return w


# Assemble the multiple-shooting MINLP, nominal guess, bounds, and index maps.
def build_problem(config: ChillerConfig, N: int = 15) -> ChillerProblem:
    if N < 1:
        raise ValueError("N must be positive.")
    c, model = config, ChillerModel(config)
    parameter = ca.MX.sym("parameters", 2*N + c.M)
    variables, lower, upper, guesses, discrete = [], [], [], [], []
    constraints, lbg, ubg = [], [], []
    states, controls, binaries, intervals, cooling = [], [], [], [], []
    objective, offset = 0, 0

    # Append a decision block with its guess, bounds, integrality, and indices.
    def add_variable(name, guess, lb, ub, integer=False):
        nonlocal offset
        variable = ca.MX.sym(name, len(guess))
        variables.append(variable)
        guesses.extend(guess)
        lower.extend(lb)
        upper.extend(ub)
        discrete.extend([integer]*len(guess))
        indices = list(range(offset, offset+len(guess)))
        offset += len(guess)
        return variable, indices

    # Append a general constraint and its lower and upper bounds.
    def constrain(expression, lb, ub):
        constraints.append(expression)
        lbg.extend(np.broadcast_to(lb, (expression.numel(),)).tolist())
        ubg.extend(np.broadcast_to(ub, (expression.numel(),)).tolist())

    xmin = [c.temperature_min]*c.n_thermal + [0.0]*(c.n_x-c.n_thermal)  # Eq. (4f); cooling memory is additional.
    xmax = [c.return_max] + [c.temperature_max]*c.M + [c.capacity]*(c.n_x-c.n_thermal)  # Eq. (4f), Table 1.
    x, indices = add_variable("X0", c.initial_state(), c.initial_state(), c.initial_state())  # Eq. (4j).
    states.append(indices)
    previous = parameter[2*N:]
    initial_v = c.initial_switches()
    nominal_flow = NOMINAL_FLOW*initial_v if c.use_active_flow else np.full(c.M, NOMINAL_FLOW)
    nominal_u = np.r_[nominal_flow, np.full(c.M, INITIAL_TEMPERATURE)]
    guess_state = c.initial_state()
    for k in range(N):
        u, indices = add_variable(f"U{k}", nominal_u,
                                 [0.0 if c.use_active_flow else c.flow_min]*c.M+[c.temperature_min]*c.M,
                                 [c.flow_max]*c.M+[c.temperature_max]*c.M)  # Eq. (4e); active-flow bounds also depend on v below.
        controls.append(indices)
        vmin = np.zeros(c.M)
        if c.permanent_on_unit is not None:
            vmin[c.permanent_on_unit] = 1.0  # Eq. (7g): optional always-on convention, configurable unit.
        v, indices = add_variable(f"V{k}", initial_v, vmin, np.ones(c.M), True)  # Eq. (4i).
        binaries.append(indices)
        intervals.extend([k]*c.M)
        if c.lift_Q_expression:
            cooling_guess = np.asarray(model.prediction_cooling(
                guess_state, nominal_u, initial_v, NOMINAL_LOAD)).T
            stage_cooling_indices = []

            # Define auxiliary cooling exactly; intermediate RK4 values receive no bounds, Eq. (1a).
            def lift_cooling(expression):
                stage = len(stage_cooling_indices) // c.M
                value, indices = add_variable(f"Q{k}_{stage}", cooling_guess[stage],
                                              [-np.inf]*c.M, [np.inf]*c.M)
                stage_cooling_indices.extend(indices)
                constrain((value-expression)/c.capacity, 0, 0)  # Eq. (1a), scaled defining equality.
                return value

            next_expression, q = model.integration_expression(
                x, u, v, parameter[N+k], c.N_int_ocp, clip=False, cooling_lift=lift_cooling)
            cooling.append(stage_cooling_indices)
            outputs = model.lifted_outputs(q, u, v)
        else:
            outputs = model.prediction_outputs(x, u, v)
            q = outputs[0]
        objective += model.cost_expression(outputs, v, parameter[k], previous)  # Eqs. (4a), (4c).
        # Eq. (4a), using v_k-v_{k-1} and applied history at k=0.
        previous = v
        constrain(ca.sum1(v), 1, np.inf)  # Eq. (4d).
        if c.use_active_flow:  # Substitute a=m*v in Eq. (4e): flow_min*v <= a <= flow_max*v.
            constrain(u[:c.M] - c.flow_min*v, 0, np.inf)  # Eq. (4e), lifted lower flow bound.
            constrain(u[:c.M] - c.flow_max*v, -np.inf, 0)  # Eq. (4e), lifted upper flow bound.
        # At fixed x0, nonnegative cooling is enforced by switch bounds in bounds().
        constrain(q/c.capacity, 0 if k else -np.inf, 1)  # Eqs. (1a), (4g): nonnegative cooling and capacity.
        if c.with_ramp_limits:
            constrain((q-x[c.n_thermal:])/c.capacity, -c.ramp_fraction, c.ramp_fraction)  # Sec. 4.3: source ramp bound.
        if not c.lift_Q_expression:
            next_expression = model.prediction_integrator(x, u, v, parameter[N+k])  # Eq. (4b).
        guess_state = np.asarray(model.prediction_integrator(guess_state, nominal_u, initial_v, NOMINAL_LOAD)).reshape(-1)
        next_x, indices = add_variable(f"X{k+1}", guess_state, xmin, xmax)
        states.append(indices)
        scale = ca.DM([1.0]*c.n_thermal+[c.capacity]*(c.n_x-c.n_thermal))
        constrain((next_expression-next_x)/scale, 0, 0)  # Eq. (4b): scaled multiple-shooting continuity.
        x = next_x
    return ChillerProblem(model, N, {"x": ca.vertcat(*variables), "f": objective,
                          "g": ca.vertcat(*constraints), "p": parameter},
                          discrete, ca.DM(guesses), ca.DM(lower), ca.DM(upper),
                          ca.DM(lbg), ca.DM(ubg), states, controls, binaries, intervals, cooling)


# Extract first-interval controls, round switches, warn on violations, and zero off-unit active flows.
def applied_control(problem, decision):
    w = np.asarray(decision).reshape(-1)
    u = w[problem.continuous_control_indices[0]].copy()
    values = w[problem.binary_indices[0]]
    if np.max(np.abs(values-np.rint(values))) > 1e-6:
        warnings.warn("Applied switches are fractional.", RuntimeWarning, stacklevel=2)
    v = np.rint(values)
    c = problem.model.config
    if np.any(v < 0) or np.any(v > 1) or sum(v) < 1:
        warnings.warn("Applied switches violate the staging constraints.", RuntimeWarning, stacklevel=2)
    if c.permanent_on_unit is not None and v[c.permanent_on_unit] != 1:
        warnings.warn("The permanently-on chiller was switched off.", RuntimeWarning, stacklevel=2)
    flow_lower = c.flow_min*v if c.use_active_flow else c.flow_min
    flow_upper = c.flow_max*v if c.use_active_flow else c.flow_max
    if np.any(u[:c.M] < flow_lower-1e-5) or np.any(u[:c.M] > flow_upper+1e-5):
        warnings.warn("Applied active flow violates its switch-dependent bounds." if c.use_active_flow
                      else "Applied mass flow violates a hard bound.", RuntimeWarning, stacklevel=2)
    if c.use_active_flow:
        u[:c.M] = np.where(v == 0, 0.0, u[:c.M])
    if np.any(u[c.M:] < c.temperature_min-1e-5) or np.any(u[c.M:] > c.temperature_max+1e-5):
        warnings.warn("Applied evaporator command violates a hard bound.", RuntimeWarning, stacklevel=2)
    return u, v


# Measure temperature, cooling-capacity, and cooling-ramp violations for a simulated step.
def physical_violations(model, state, u, v, next_state, *, cooling=None):
    c = model.config
    thermal = next_state[:c.n_thermal]
    lo = np.full(c.n_thermal, c.temperature_min)
    hi = np.r_[c.return_max, np.full(c.M, c.temperature_max)]
    q = model.evaluate(state, u, v)[0] if cooling is None else cooling
    ramp = 0.0
    if c.with_ramp_limits:
        ramp = max(0.0, float(np.max(np.abs(q-state[c.n_thermal:])-c.ramp_fraction*c.capacity)))
    return {"temperature_C": max(0.0, float(np.max(lo-thermal)), float(np.max(thermal-hi))),
            "capacity_kW": max(0.0, float(-np.min(q)), float(np.max(q-c.capacity))),
            "ramp_kW": ramp}