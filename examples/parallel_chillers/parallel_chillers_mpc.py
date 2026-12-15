"""Closed-loop nonlinear MPC comparison, Eq. (4).

J. Boldocky, C. Faulkner, E. Michael, M. Gulan, A. Tuor, and J. Drgona,
Data Center Chiller Plant Optimization via Mixed-Integer Nonlinear
Differentiable Predictive Control, 2026. https://arxiv.org/pdf/2603.28323v1
Parameters: paper Table 1; data: pnnl/MI-DPC commit 31ce8e6dd68c5d27bb4ac202d44fe82c3c7fbb54.
Model implementation and data: https://github.com/pnnl/MI-DPC
"""
from __future__ import annotations

from dataclasses import asdict
import importlib.util
import json
import logging
from pathlib import Path
import warnings
from time import perf_counter

import casadi as ca
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mpc_implementation import AdvancedStepMPC, CaminoSolver, ThreePhaseOptions, ThreePhaseSolver, prepare_mpc_initial_guess
from mpc_implementation import AcadosAdvancedStepMPC, AcadosThreePhaseSolver

from parallel_chillers_model import (
    ChillerConfig, ChillerProblem, COP_COEFFICIENTS, SEED, applied_control,
    build_problem, demand_record, physical_violations,
)
from parallel_chillers_rbc import RuleBasedController

M = 3 # number of chillers
USE_ACTIVE_FLOW = True  # True: a=v*m reformulation to reduce nonlinearity; False: paper's m controls (Eqs. (1), (3c), (4e)).
LIFT_Q_EXPRESSION = False  # Introduce auxiliary cooling at shooting nodes and RK4 stages, Eq. (1a).
PERMANENT_ON_UNIT = 0
WITH_RAMP_LIMITS = False

DT = 180.0
N = 15 # 15
M_O = 2
MO_MIQP_SLACK_MODE = "ineq_all"
# Mode	Softened constraints
# "none"	None
# "eq"	General equalities
# "ineq_general"	General inequalities supplied through lbg/ubg
# "ineq_box"	Eligible continuous-variable bounds
# "ineq_all"	General inequalities and eligible box bounds
# "all"	General equalities, inequalities, and eligible box bounds
MO_MIQP_SLACK_PENALTY_NORM = "l2"
MO_MIQP_SLACK_PENALTY = 1e4
M_F = 4
MF_MIQP_SLACK_MODE = "ineq_all" # none
MF_MIQP_SLACK_PENALTY_NORM = "l2"
MF_MIQP_SLACK_PENALTY = 1e4
N_DAYS = 0.25
N_int_ocp = 1
N_int_sim = 4

RUN_THREE_PHASE = True
RUN_AS_MO = True
RUN_AS_MF = True
# acados controllers, all with AcadosMixedIntegerOcpSolver (binaries by branch and bound in DAQP):
RUN_ACADOS_THREE_PHASE = True  # Relaxed SQP -> one MIQP iteration -> SQP with fixed binaries, every step.
RUN_ACADOS_AS = True  # Preparation: SQP on the shifted guess (see ACADOS_PREPARATION); feedback: one MIQP iteration.
RUN_ACADOS_AS_MF = True  # As above, binary constraints only in the first M_F intervals.
RUN_RBC = True
RUN_BONMIN = False
RUN_CAMINO = False

WARM_START_BONMIN = True

CAMINO_MAX_TIME = 20.0  # Seconds per MPC solve.
CAMINO_MAX_ITERATIONS = 50
CAMINO_MIP_SOLVER = "gurobi"

# acados: attributes of ocp.solver_options (the counterpart of ipopt_options). The stationarity
# tolerance is scaled to the cost magnitude; ACADOS_SOFT_PENALTY adds elastic slacks to the nonlinear
# path constraints and state bounds (a cold-start aid, see AcadosOcp description; None = hard).
# qp_solver_iter_max: DAQP iteration limit; long horizons need more than the 500 of acados_ocp(), and
# QPs stopped at the limit let the SQP diverge.
# globalization: AcadosMixedIntegerOcpSolver forces the full step in the MIQP iteration, so the relaxed
# and fixed-binary SQPs can use a line search. MERIT_BACKTRACKING with full dual steps costs no extra
# iterations here (without globalization_full_step_dual, the fixed-binary SQP needs about twice as many);
# FUNNEL_L1PEN_LINESEARCH made the first MIQP of the advanced-step controllers infeasible at N=40.
# qp_solver_warm_start: DAQP starts from the previous active set, which cuts the QP iterations of the
# SQPs by a factor of 2-4 (the branch and bound of the MIQP is unaffected).
ACADOS_OPTIONS = {"nlp_solver_max_iter": 200, "nlp_solver_tol_stat": 1.0, "qp_solver_iter_max": 5000,
                  "globalization": "MERIT_BACKTRACKING", "globalization_full_step_dual": 1,
                  "qp_solver_warm_start": 1}
ACADOS_SOFT_PENALTY = None
# Advanced-step preparation: "fixed_binaries" (acados example: SQP with the shifted binaries fixed)
# or "relaxed" (relaxed SQP, as the RNLP of the CasADi advanced-step controllers).
ACADOS_PREPARATION = "fixed_binaries"
ACADOS_CODE_DIRECTORY = Path(__file__).with_name("acados_code")  # Generated C code and json files.
ACADOS_KINDS = ("acados", "acados_as", "acados_mf")

MIP_SOLVER = "daqp"
#MIP_SOLVER = "gurobi"
GUROBI_SEED = 210
GUROBI_SINGLE_THREAD = True
GUROBI_OPTIONS = {  # ThreePhase/advanced-step only; CAMINO uses its own settings.
    "Heuristics": 0.01,  # Target 1% of runtime for feasibility heuristics (default: 5%).
    "Presolve": 0,  # Conservative presolve, still enabled.
    "PrePasses": 0,  # Limit presolve to three passes.
    "Cuts": 1,  # Moderate cut generation, still enabled.
}
SHOW_PLOTS = True
SAVE_RESULTS = False  # Write trajectories, summaries, and figures when enabled.
PLOT_INDIVIDUAL_CONTROLLERS = False
SOLVER_LOGS = False
FEASIBILITY_TOL = 1e-4
OUTPUT_DIRECTORY = Path(__file__).with_name("results")

SMOKE_RUN = False
SMOKE_STEPS = 30


def solver_options(
    problem: ChillerProblem, *, M_f: int | None = None, M_o: int | None = None,
    miqp_slack_mode: str = "none",
) -> ThreePhaseOptions:
    c = problem.model.config
    settings = {"OutputFlag": 0, "LogToConsole": 0, "Seed": GUROBI_SEED, "IntFeasTol": 1e-6, "OptimalityTol": 1e-6, "FeasibilityTol": 1e-6,
                "Method": 1, **GUROBI_OPTIONS}
    if GUROBI_SINGLE_THREAD:
        settings["Threads"] = 1
    return ThreePhaseOptions(
        mip_solver=MIP_SOLVER, enable_miqp=True, enable_pycombina=M_o is not None,
        binary_controls_one_hot=False, n_x=c.n_x, n_u=2*c.M, n_v=c.M, N=problem.N,
        M_o=M_o, M_f=M_f,
        miqp_slack_mode=miqp_slack_mode,
        miqp_slack_penalty_norm=MF_MIQP_SLACK_PENALTY_NORM if M_f is not None else MO_MIQP_SLACK_PENALTY_NORM,
        miqp_slack_penalty=MF_MIQP_SLACK_PENALTY if M_f is not None else MO_MIQP_SLACK_PENALTY,
        binary_intervals=problem.binary_intervals, state_indices=problem.state_indices,
        continuous_control_indices=problem.continuous_control_indices,
        initial_state_indices=problem.state_indices[0],
        shift_initial_guess_enabled=not c.lift_Q_expression,  # Shift lifted auxiliaries explicitly in this example.
        solve_miqp_in_preparation=False, solve_pnlp_in_feedback=False,
        ipopt_options={"ipopt.print_level": 0, "print_time": False, "ipopt.max_iter": 1000,
                       "ipopt.tol": 1e-7, "ipopt.bound_relax_factor": 1e-8},
        gurobi_options={"gurobi": settings},
        pycombina_options={"time_grid": np.arange(problem.N+1)*c.dt},
    )


# Build the acados OCP with its own code-export directory (every controller needs a unique name).
def build_acados_ocp(problem: ChillerProblem, name: str, *, code_directory=None, options=None, soft_penalty=None):
    options = ACADOS_OPTIONS if options is None else options
    soft_penalty = ACADOS_SOFT_PENALTY if soft_penalty is None else soft_penalty
    ocp = problem.acados_ocp(name, soft_penalty=soft_penalty, **options)
    ocp.code_gen_options.code_export_directory = str(Path(code_directory or ACADOS_CODE_DIRECTORY)/name)
    ocp.code_gen_options.json_file = name+".json"  # Written to the code export directory.
    return ocp


# Index grids (N, n) of the continuous and binary controls in the flat acados decision vector.
def acados_grids(solver):
    binary = solver.discrete[solver.control_indices]
    return solver.control_indices[~binary].reshape(solver.N, -1), solver.control_indices[binary].reshape(solver.N, -1)


# Flat acados bounds for the measured state: x0 = [state, previous switches] plus the first-interval
# adjustments of ChillerProblem.bounds (negative initial cooling within the feasibility tolerance).
def acados_state_and_bounds(problem, solver, state, previous, allow_negative_initial_cooling=False):
    lower, upper = solver.default_lbx.copy(), solver.default_ubx.copy()
    initial = problem.acados_initial_state(state, previous)
    lower[solver.state_indices[0]] = upper[solver.state_indices[0]] = initial
    try:
        first = problem.acados_bounds(state, cooling_tolerance=FEASIBILITY_TOL)
    except RuntimeError as error:  # Same warning-only guard as the benchmark's CasADi controllers.
        if not allow_negative_initial_cooling or "negative initial cooling" not in str(error):
            raise
        warnings.warn(f"{error} Continuing with nominal control bounds.", RuntimeWarning, stacklevel=2)
        return initial, lower, upper
    lower[solver.control_indices[0]], upper[solver.control_indices[0]] = first["lbu_0"], first["ubu_0"]
    memory = solver.state_indices[1][:problem.model.config.n_x]
    lower[memory], upper[memory] = first["lbx_1"], first["ubx_1"]
    return initial, lower, upper


class AcadosController:
    """Closed-loop acados controller (AcadosMixedIntegerOcpSolver), shared by this example and the benchmarks.

    kind: "acados" (three-phase: relaxed SQP -> one MIQP iteration -> fixed-binary SQP, every step),
    "acados_as" (advanced step, binary constraints on the full horizon) or "acados_mf" (advanced step,
    binary constraints only in the first ``binary_horizon`` intervals, default M_F).
    Code generation and compilation happen in the constructor.
    """

    def __init__(self, problem: ChillerProblem, kind: str, *, binary_horizon: int | None = None,
                 name: str | None = None, code_directory=None, preparation: str | None = None,
                 options: dict | None = None, soft_penalty: float | None = None):
        if kind not in ACADOS_KINDS:
            raise ValueError(f"Unknown acados controller kind: {kind}")
        if kind == "acados_mf" and binary_horizon is None:
            binary_horizon = M_F
        if kind == "acados_as" and binary_horizon is not None:
            raise ValueError("acados_as uses the full horizon; use acados_mf for a partial one.")
        self.problem, self.kind = problem, kind
        self.binary_horizon = binary_horizon
        name = name or "chiller_"+kind
        directory = Path(code_directory or ACADOS_CODE_DIRECTORY)
        directory.mkdir(parents=True, exist_ok=True)
        ocp = build_acados_ocp(problem, name, code_directory=directory, options=options, soft_penalty=soft_penalty)
        if kind == "acados":
            self.controller = None
            # Keep the multipliers of the previous step (the primal guess is set anyway): fewer SQP
            # iterations than starting every step from zero duals.
            self.solver = AcadosThreePhaseSolver(name, ocp, problem.acados_binary_indices,
                                                 binary_horizon=binary_horizon, reset_before_solve=False)
        else:
            self.controller = AcadosAdvancedStepMPC(
                name, ocp, problem.acados_binary_indices, binary_horizon=binary_horizon,
                preparation=ACADOS_PREPARATION if preparation is None else preparation)
            self.solver = self.controller.solver
        self.grids = acados_grids(self.solver)
        self.nominal = ca.DM(self.solver.flatten(*problem.acados_initial_guess()))
        self.last_solution = None  # Flat acados solution of the previous step (shifted warm start).

    @property
    def check_nlp(self):
        """Only the three-phase result is NLP-feasible; the advanced-step result is one SQP iteration."""
        return self.kind == "acados"

    def step(self, state, previous, raw, filtered, *, allow_negative_initial_cooling=False):
        """One MPC step for the measured state; raw/filtered are the N-sample forecasts.

        Returns the CasADi decision vector, the preparation and feedback wall times [s] and the details.
        Raises RuntimeError if a phase fails.
        """
        problem, solver, controller = self.problem, self.solver, self.controller
        start = perf_counter()
        initial, lower, upper = acados_state_and_bounds(
            problem, solver, state, previous, allow_negative_initial_cooling)
        parameter = problem.acados_parameters(raw, filtered)
        # Shifted previous solution (nominal guess at the first step) with the measured initial state.
        guess = prepare_mpc_initial_guess(self.nominal, self.last_solution, solver.state_indices,
                                          *self.grids, initial, True)
        if controller is None:
            result = solver.solve(x0=guess, lbx=lower, ubx=upper, p=parameter)
            prep_time, feedback_time = 0.0, perf_counter()-start
            details = {"stats": result.stats, "timings": result.timings}
            check_stats(result.stats)
            flat = result.solution["x"]
        else:
            # As for the CasADi advanced-step controllers, the measured state is used as the predicted
            # one; the measured data are set again in the feedback phase.
            preparation = controller.preparation_phase(guess, lower, upper, p=parameter)
            prep_time = perf_counter()-start
            details = {"preparation_stats": preparation.stats, "timings": dict(preparation.timings)}
            if not preparation.stats["preparation_nlp"]["success"]:  # The feedback can still recover.
                logging.warning("%s: preparation SQP returned %s", self.kind,
                                preparation.stats["preparation_nlp"]["return_status"])
            feedback_start = perf_counter()
            feedback = controller.feedback_phase(lower, upper)
            feedback_time = perf_counter()-feedback_start
            details["stats"] = feedback.stats
            details["timings"].update(feedback.timings)
            check_stats(feedback.stats)
            flat = feedback.solution["x"]
        self.last_solution = ca.DM(flat)
        return casadi_decision(problem, solver, flat, filtered), prep_time, feedback_time, details


# Map a flat acados solution to the CasADi decision vector used by the checks and the plant loop.
def casadi_decision(problem, solver, flat, filtered):
    c = problem.model.config
    states, controls = solver.unflatten(flat)
    decision = problem.acados_decision(states, controls)
    if problem.cooling_indices:  # Lifted formulation: acados solves the unlifted one, so recover Q.
        for k in range(problem.N):
            stages = problem.model.prediction_cooling(
                states[k][:c.n_x], controls[k][:2*c.M], controls[k][2*c.M:], filtered[k])
            decision[problem.cooling_indices[k]] = np.asarray(stages).T.reshape(-1)
    return decision


def check_stats(stats):
    failures = [f"{phase}: {value.get('return_status', 'unknown')}"
                for phase, value in stats.items()
                if isinstance(value, dict) and "success" in value and not value["success"]]
    if failures:
        raise RuntimeError("; ".join(failures))


def compact_stats(value):
    if isinstance(value, list):
        return [compact_stats(item) for item in value]
    if isinstance(value, dict):
        result = {key: compact_stats(item) for key, item in value.items()
                  if key not in ("pool_solutions", "pool_obj_val", "iterations")}
        if isinstance(value.get("iterations"), dict):
            result["final_residuals"] = {key: item[-1] for key, item in value["iterations"].items()
                                         if key in ("inf_pr", "inf_du") and len(item)}
        return result
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def check_solution(problem, decision, parameter, state, kind, check_nlp=False, M_f=None, bounds=None):
    values = np.asarray(decision, dtype=float).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise RuntimeError("Solver returned nonfinite decision variables.")
    indices = np.asarray(problem.binary_indices)
    binary = values[indices[:M_f] if M_f is not None else indices]
    if np.max(np.abs(binary-np.rint(binary))) > 1e-6:
        raise RuntimeError("Reconstruction is fractional inside the integer horizon.")
    if kind in ("three_phase", "bonmin", "camino") or check_nlp:
        lower, upper = problem.bounds(state, cooling_tolerance=FEASIBILITY_TOL) if bounds is None else bounds
        residual = np.asarray(ca.Function("verify_g", [problem.nlp["x"], problem.nlp["p"]],
                                          [problem.nlp["g"]])(decision, parameter)).reshape(-1)
        violation = max(0.0, float(np.max(np.asarray(lower).reshape(-1)-values)),
                        float(np.max(values-np.asarray(upper).reshape(-1))),
                        float(np.max(np.asarray(problem.lbg).reshape(-1)-residual)),
                        float(np.max(residual-np.asarray(problem.ubg).reshape(-1))))
        if violation > FEASIBILITY_TOL:
            raise RuntimeError(f"Final NLP violates hard constraints by {violation:.3g}.")


def new_record(state, *, M_f=None, M_o=None):
    return {"states": [state.copy()], "continuous": [], "binary": [], "cooling": [],
            "chiller_power": [], "pump_power": [], "stage_cost": [], "preparation": [],
            "feedback": [], "steps": [], "failure": None, "M_f": M_f, "M_o": M_o}


def append_interval(record, model, state, continuous, switches, raw, filtered, previous,
                    preparation_time, feedback_time, details):
    outputs = model.evaluate(state, continuous, switches)
    q, chiller, pump = outputs
    next_state = model.step(state, continuous, switches, filtered)
    violations = physical_violations(model, state, continuous, switches, next_state, cooling=q)
    prediction = np.asarray(model.prediction_integrator(state,continuous,switches,filtered)).reshape(-1)
    requested = np.asarray(model.prediction_outputs(state,continuous,switches)[0]).reshape(-1)
    details = {**details, "actuator_prediction_difference_kW": float(np.max(np.abs(requested-q))),
               "thermal_prediction_difference_C": float(np.max(np.abs(prediction[:model.config.n_thermal]-next_state[:model.config.n_thermal])))}
    record["states"].append(next_state.copy())
    for key, value in (("continuous", continuous), ("binary", switches), ("cooling", q),
                       ("chiller_power", chiller), ("pump_power", pump)):
        record[key].append(value.copy())
    record["stage_cost"].append(model.stage_cost(state, continuous, switches, raw, previous, outputs=outputs))
    record["preparation"].append(preparation_time)
    record["feedback"].append(feedback_time)
    record["steps"].append({**compact_stats(details), "violations": violations})
    return next_state, violations


def run_controller(problem, raw, filtered, count, kind):
    if kind not in ("three_phase", "mo", "mf", "rbc", "bonmin", "camino") + ACADOS_KINDS:
        raise ValueError(f"Unknown controller kind: {kind}")
    model, c = problem.model, problem.model.config
    state, previous = c.initial_state(), c.initial_switches()
    partial = {"M_f": M_F if kind in ("mf", "acados_mf") else None, "M_o": M_O if kind == "mo" else None}
    record = new_record(state, **partial)
    last_solution = None
    guess = ca.DM(problem.x0)
    solver = controller = rbc = None
    if kind == "rbc":
        rbc = RuleBasedController(model)
    elif kind == "bonmin":
        if not ca.has_nlpsol("bonmin"):
            raise RuntimeError("Bonmin plugin is unavailable.")
        solver = ca.nlpsol("chiller_bonmin", "bonmin", problem.nlp,
                           {"discrete": problem.discrete, "bonmin.bb_log_level": 0,
                            "bonmin.nlp_log_level": 0,
                            "print_time": False})
    elif kind == "camino":
        solver = CaminoSolver("chiller_camino", problem.nlp, problem.discrete,
                              mip_solver=CAMINO_MIP_SOLVER, max_time=CAMINO_MAX_TIME,
                              max_iterations=CAMINO_MAX_ITERATIONS, hessian_not_psd=True)
    elif kind == "three_phase":
        solver = ThreePhaseSolver("chiller_3p", problem.nlp, problem.discrete, solver_options(problem))
    elif kind in ACADOS_KINDS:
        try:  # Code generation and compilation happen here, outside the timed MPC steps.
            acados = AcadosController(problem, kind)
        except ImportError as exc:
            raise RuntimeError(f"acados is unavailable: {exc}") from exc
    else:
        controller = AdvancedStepMPC("chiller_as_"+kind, problem.nlp, problem.discrete,
                                     solver_options(problem, **partial, miqp_slack_mode=(
                                         MO_MIQP_SLACK_MODE if kind == "mo" else MF_MIQP_SLACK_MODE)))
    nominal = guess
    for k in range(count):
        start, prep_time = perf_counter(), 0.0
        details = {}
        try:
            parameter = problem.parameters(raw[k:k+problem.N], filtered[k:k+problem.N], previous)
            if rbc is not None:
                continuous, switches = rbc(state)
                feedback_time = perf_counter()-start
                details = {"status": "RBC applied", "timings": {"total_feedback": feedback_time}}
            elif kind in ACADOS_KINDS:
                decision, prep_time, feedback_time, details = acados.step(
                    state, previous, raw[k:k+problem.N], filtered[k:k+problem.N])
                check_solution(problem, decision, parameter, state, kind, check_nlp=acados.check_nlp,
                               M_f=partial["M_f"])
                continuous, switches = applied_control(problem, decision)
            elif controller is not None:
                if c.lift_Q_expression:
                    shift_start = perf_counter()
                    guess = prepare_mpc_initial_guess(
                        problem.x0, last_solution, problem.state_indices, problem.warm_start_control_indices,
                        problem.binary_indices, state, True)
                    shift_time = perf_counter()-shift_start
                lower, upper = problem.bounds(state, cooling_tolerance=FEASIBILITY_TOL)
                preparation = controller.preparation_phase(
                    guess, lower, upper, problem.lbg, problem.ubg,
                    predicted_state=state, previous_solution=last_solution, p=parameter)
                if c.lift_Q_expression:
                    preparation.timings["total_preparation"] += shift_time
                prep_time = preparation.timings["total_preparation"]
                details = {"preparation_stats": preparation.stats, "timings": preparation.timings}
                check_stats(preparation.stats)
                if preparation.pycombina_binary is not None and c.permanent_on_unit is not None:
                    py_binary = np.asarray(preparation.pycombina_binary).reshape(problem.N, c.M)
                    if not np.all(py_binary[:, c.permanent_on_unit] == 1):
                        raise RuntimeError("PyCombina switched off the permanently-on unit.")
                feedback = controller.feedback_phase(state, preparation, p=parameter)
                check_stats(feedback.stats)
                decision = feedback.solution["x"]
                check_solution(problem, decision, parameter, state, kind, M_f=controller.options.M_f)
                continuous, switches = applied_control(problem, decision)
                feedback_time = feedback.timings["total_feedback"]
                last_solution = ca.DM(decision)
                details = {"stats": feedback.stats, "preparation_stats": preparation.stats,
                           "timings": {**preparation.timings, **feedback.timings}}
            else:
                guess = prepare_mpc_initial_guess(
                    problem.x0, last_solution, problem.state_indices, problem.warm_start_control_indices,
                    problem.binary_indices, state, kind != "bonmin" or WARM_START_BONMIN)
                lower, upper = problem.bounds(state, cooling_tolerance=FEASIBILITY_TOL)
                solve_start = perf_counter()
                result = solver(x0=guess, lbx=lower, ubx=upper, lbg=problem.lbg, ubg=problem.ubg, p=parameter) if kind == "bonmin" else solver.solve(
                    x0=guess, lbx=lower, ubx=upper, lbg=problem.lbg, ubg=problem.ubg, p=parameter)
                feedback_time = perf_counter()-solve_start
                stats = {"bonmin": solver.stats()} if kind == "bonmin" else result.stats
                timings = {"total_feedback": feedback_time} if kind == "bonmin" else result.timings
                if kind == "camino":
                    stats = {"camino": stats}
                    timings = {**timings, "total_feedback": feedback_time}
                details = {"stats": stats, "timings": timings}
                check_stats(stats)
                decision = result["x"] if kind == "bonmin" else result.solution["x"]
                check_solution(problem, decision, parameter, state, kind)
                continuous, switches = applied_control(problem, decision)
                last_solution = ca.DM(decision)
            next_state, violations = append_interval(
                record, model, state, continuous, switches, raw[k], filtered[k], previous,
                prep_time, feedback_time, details)
            state, previous = next_state, switches
            if kind != "rbc" and max(violations.values()) > FEASIBILITY_TOL:
                logging.warning("%s step %d: simulated physical constraint violations: %s",
                                kind, k, violations)
        except (RuntimeError, ValueError) as exc:
            phase_solver = controller.solver if controller is not None else solver
            if kind in ACADOS_KINDS:
                details["last_nlp"] = compact_stats(acados.solver._last_nlp_stats)
            elif phase_solver is not None and kind not in ("bonmin", "camino"):
                for phase, function in (("last_nlp", phase_solver._nlp_solver),
                                        ("last_miqp", phase_solver._mip_solver),
                                        ("last_fixed_qp", phase_solver._fixed_qp_solver)):
                    if function is None:
                        continue
                    try:
                        details[phase] = compact_stats(function.stats())
                    except RuntimeError:
                        pass
            record["failure"] = {"step": k, "message": str(exc), "elapsed_seconds": perf_counter()-start,
                                 "preparation_seconds": prep_time, "details": compact_stats(details)}
            failed = [f"{phase.removeprefix('last_')}: {value.get('return_status', 'unknown')}"
                      for phase, value in details.items() if phase.startswith("last_")
                      and isinstance(value, dict) and value.get("success") is False]
            print(f"{kind} failed at step {k}: {'; '.join(failed) if failed else str(exc)}", flush=True)
            break
        if (k+1) % 40 == 0:
            print(f"{kind}: {k+1}/{count} intervals", flush=True)
    return record


def metrics(record, raw, config):
    K = len(record["binary"])
    if K == 0:
        return {"completed_steps": 0, "failures": int(record["failure"] is not None)}
    binary = np.asarray(record["binary"])
    switches = np.diff(np.vstack([config.initial_switches(), binary]), axis=0)
    violations = [step["violations"] for step in record["steps"]]
    chiller = float(np.sum(record["chiller_power"])*config.dt/3600)
    pump = float(np.sum(record["pump_power"])*config.dt/3600)
    return {"completed_steps": K, "energy_kWh": chiller+pump, "chiller_kWh": chiller,
            "pump_kWh": pump, "tracking_RMSE_kW": float(np.sqrt(np.mean((np.sum(record["cooling"],axis=1)-raw[:K])**2))),
            "switches": int(np.sum(np.abs(switches))), "stage_sum_cost": float(sum(record["stage_cost"])),
            "temperature_violation_C": max(v["temperature_C"] for v in violations),
            "ramp_violation_kW": max(v["ramp_kW"] for v in violations),
            "capacity_violation_kW": max(v["capacity_kW"] for v in violations),
            "temperature_violation_intervals": sum(v["temperature_C"] > FEASIBILITY_TOL for v in violations),
            "ramp_violation_intervals": sum(v["ramp_kW"] > FEASIBILITY_TOL for v in violations),
            "max_actuator_prediction_difference_kW": max(s.get("actuator_prediction_difference_kW",0) for s in record["steps"]),
            "max_thermal_prediction_difference_C": max(s.get("thermal_prediction_difference_C",0) for s in record["steps"]),
            "failures": int(record["failure"] is not None),
            "mean_preparation_s": float(np.mean(record["preparation"])),
            "max_preparation_s": float(np.max(record["preparation"])),
            "mean_feedback_s": float(np.mean(record["feedback"])),
            "max_feedback_s": float(np.max(record["feedback"]))}


def json_value(value):
    if isinstance(value, (np.ndarray, ca.DM)):
        return np.asarray(value).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def print_summary(summary):
    headings = ["Algorithm", "Steps", "kWh", "RMSE[kW]", "Switches", "Prep[s]", "Feedback[s]", "Fail"]
    rows = [[label, str(m["completed_steps"]), f"{m.get('energy_kWh', float('nan')):.3f}",
             f"{m.get('tracking_RMSE_kW', float('nan')):.3f}", str(m.get("switches", 0)),
             f"{m.get('mean_preparation_s', 0):.4f}/{m.get('max_preparation_s', 0):.4f}",
             f"{m.get('mean_feedback_s', 0):.4f}/{m.get('max_feedback_s', 0):.4f}", str(m["failures"])]
            for label, m in summary.items()]
    print("Preparation/feedback: mean/max seconds.")
    print(ThreePhaseSolver._format_table(rows, headings, left_aligned=(0,)))


def save_records(directory, problem, records, raw, filtered, count, mode, *, save_results=False, print_table=True, camino_settings=None):
    if save_results:
        directory.mkdir(parents=True, exist_ok=True)
    summary = {}
    for label, record in records.items():
        name = label.lower().replace(" ", "_").replace("=", "_").replace("-", "_")
        arrays = {key: np.asarray(record[key]) for key in (
            "states", "continuous", "binary", "cooling", "chiller_power", "pump_power",
            "stage_cost", "preparation", "feedback")}
        if save_results:
            np.savez_compressed(directory/(name+".npz"), **arrays, raw_demand=raw,
                                filtered_demand=filtered)
        summary[label] = metrics(record, raw, problem.model.config)
        if save_results:
            (directory/(name+"_solver.json")).write_text(
                json.dumps(compact_stats({"steps": record["steps"], "failure": record["failure"]}),
                           default=json_value, indent=2), encoding="utf-8")
    metadata = {"config": asdict(problem.model.config), "N": problem.N, "requested_steps": count,
                "mode": mode, "seed": SEED,
                "thermal_state_dimension": problem.model.config.n_thermal,
                "shooting_state_dimension": problem.model.config.n_x, "mip_solver": MIP_SOLVER,
                "gurobi_seed": GUROBI_SEED, "single_thread": GUROBI_SINGLE_THREAD,
                "camino_settings": camino_settings if camino_settings is not None else {
                    "max_time": CAMINO_MAX_TIME, "max_iterations": CAMINO_MAX_ITERATIONS,
                    "mip_solver": CAMINO_MIP_SOLVER},
                "capacity_per_unit_kW": problem.model.config.capacity,
                "control_parameterization": "active_flow=a=v*m; evaporator_temperature",
                "pump_coefficient": problem.model.config.gamma,
                "flow_bounds_kg_s": [problem.model.config.flow_min, problem.model.config.flow_max],
                "active_flow_bounds_kg_s": [0.0, problem.model.config.flow_max],
                "supply_evaporator_bounds_C": [problem.model.config.temperature_min, problem.model.config.temperature_max],
                "return_bounds_C": [problem.model.config.temperature_min, problem.model.config.return_max],
                "COP_coefficients": COP_COEFFICIENTS,
                "solver_settings": {"gurobi": solver_options(problem).gurobi_options,
                                    "ipopt": solver_options(problem).ipopt_options,
                                    "acados": {"options": ACADOS_OPTIONS, "soft_penalty": ACADOS_SOFT_PENALTY,
                                               "preparation": ACADOS_PREPARATION}},
                "partial_horizons": {label: {key: record.get(key) for key in ("M_f", "M_o")}
                                     for label, record in records.items()},
                "metrics": summary}
    if save_results:
        (directory/"summary.json").write_text(json.dumps(metadata, default=json_value, indent=2), encoding="utf-8")
    if print_table:
        print_summary(summary)
    return summary


def main():
    logging.basicConfig(level=logging.INFO if SOLVER_LOGS else logging.WARNING, format="%(message)s")
    count = SMOKE_STEPS if SMOKE_RUN else int(N_DAYS*86400/DT)
    config = ChillerConfig(M=M, dt=DT, with_ramp_limits=WITH_RAMP_LIMITS,
                           permanent_on_unit=PERMANENT_ON_UNIT, N_int_ocp=N_int_ocp,
                           N_int_sim=N_int_sim, use_active_flow=USE_ACTIVE_FLOW, lift_Q_expression=LIFT_Q_EXPRESSION)
    enabled = [("3P-MIQP", "three_phase", RUN_THREE_PHASE), (f"AS-MIQP Mo={M_O}", "mo", RUN_AS_MO),
               (f"AS-MIQP Mf={M_F}", "mf", RUN_AS_MF), ("3P-acados", "acados", RUN_ACADOS_THREE_PHASE),
               ("AS-acados", "acados_as", RUN_ACADOS_AS), (f"AS-acados Mf={M_F}", "acados_mf", RUN_ACADOS_AS_MF),
               ("RBC", "rbc", RUN_RBC), ("Bonmin", "bonmin", RUN_BONMIN), ("CAMINO SBMIQP", "camino", RUN_CAMINO)]
    if not any(flag for _, _, flag in enabled):
        raise ValueError("Enable at least one controller.")
    uses_acados = any(flag and kind in ACADOS_KINDS for _, kind, flag in enabled)
    if RUN_AS_MO and importlib.util.find_spec("pycombina") is None:
        raise RuntimeError("The M_o controller requires PyCombina; install it in this interpreter.")
    if uses_acados and importlib.util.find_spec("acados_template") is None:
        raise RuntimeError("The acados controllers require acados_template; install acados and its Python interface.")
    if any(flag and kind not in ("rbc", "bonmin", "camino") + ACADOS_KINDS for _, kind, flag in enabled) and not ca.has_conic(MIP_SOLVER):
        raise RuntimeError(f"CasADi {MIP_SOLVER} conic plugin is unavailable.")
    problem = build_problem(config, N)
    raw, filtered = demand_record(config, count+N)
    flow_name = "activeflow" if USE_ACTIVE_FLOW else "massflow"
    if LIFT_Q_EXPRESSION:
        flow_name += "_liftedQ"
    directory = OUTPUT_DIRECTORY/f"table1_{flow_name}_M{M}_{'ramp' if WITH_RAMP_LIMITS else 'smooth'}_DT{DT:g}s_{count}steps"
    records = {}
    for label, kind, flag in enabled:
        if flag:
            print(f"Running {label}: M={M}, N={N}, DT={DT:g}s, {count} intervals", flush=True)
            records[label] = run_controller(problem, raw, filtered, count, kind)
            summary = save_records(directory, problem, records, raw, filtered, count, "closed_loop", print_table=False, save_results=SAVE_RESULTS)
    print_summary(summary)
    from parallel_chillers_plotting import plot_records
    plot_records(problem, records, raw, directory, show=SHOW_PLOTS, plot_individual=PLOT_INDIVIDUAL_CONTROLLERS, save_results=SAVE_RESULTS)
    return records


if __name__ == "__main__":
    main()