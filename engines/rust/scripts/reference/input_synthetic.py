"""Synthetic qdyn inputs for the input oracle (not Q fixtures).

Tracked Q inputs are mostly QligFEP templates (rejected by Q because of
placeholders such as T_VAR); input_corpus.py adds instantiated copies of
those. The cases here cover every other branch of md.f90::initialize: the
periodic box (NVT, NPT, control_box, put back in box), defaults for absent
sections, obsolete keys, invalid values, every restraint section,
[lambdas] and [trajectory_atoms] edge cases, and Q's keyword-file quirks.
Q decides acceptance; rustFEP must agree and reproduce the accepted state.
"""
import re

BASE = """[MD]
steps                     100
stepsize                  1.0
temperature               298.0
bath_coupling             100
random_seed               1234
initial_temperature       298.0
shake_solvent             on
shake_hydrogens           off
shake_solute              off
lrf                       on
separate_scaling          on

[cut-offs]
solute_solvent            10
solute_solute             10
solvent_solvent           10
q_atom                    99
lrf                       99

[sphere]
shell_force               10.0
shell_radius              15

[solvent]
radial_force              60.0
polarization              on
polarization_force        20.0

[intervals]
non_bond                  25
output                    5
energy                    10
trajectory                100
temperature               7

[files]
topology                  system.top
final                     final.re
trajectory                run.dcd
energy                    run.en
fep                       system.fep

[lambdas]
0.500 0.500

[sequence_restraints]
1 10 5.0 0
11 20 2.5 1 1

[distance_restraints]
4799 4844 0.0 0.2 2.0 0
1:CA 2:CB 1.0 1.5 3.0 1

[atom_restraints]
5 1.0 2.0 3.0 10.0 10.0 5.0 0

[angle_restraints]
1 2 3 109.5 50.0 0

[wall_restraints]
1 100 25.0 2.0 0.5 10.0 1
"""

PBC = """[PBC]
rigid_box_center          on
constant_pressure         {cp}
{extra}
put_solvent_back_in_box   on
put_solute_back_in_box    off

"""


def section(text, name, body):
    """Replace a section's body (up to the next section) with `body`."""
    pattern = re.compile(r"(\[" + re.escape(name) + r"\]\n)(.*?)(?=\n\[|\Z)", re.S)
    return pattern.sub(lambda m: m.group(1) + body, text, count=1)


def drop(text, name):
    return re.sub(r"\[" + re.escape(name) + r"\]\n.*?(?=\n\[|\Z)", "", text, count=1, flags=re.S)


def instantiate(text):
    """Fill QligFEP template placeholders with plausible values."""
    return (text.replace("T_VAR", "298.0").replace("FEP_VAR", "system.fep").replace("SEED_VAR", "1234"))


def cases():
    pbc_nvt = PBC.format(cp="off", extra="control_box 40.0 41.0 42.5") + BASE
    pbc_npt = PBC.format(cp="on", extra="max_volume_displ 30.0\npressure_seed 777\npressure 1.5") + BASE
    out = {
        "base": BASE,
        "pbc_nvt_control_box": pbc_nvt,
        "pbc_npt": section(pbc_npt, "intervals", "non_bond 25\noutput 5\nenergy 10\ntrajectory 100\nvolume_change 20\n"),
        "reject_pbc_npt_missing_intervals": section(pbc_npt, "intervals", "non_bond 25\noutput 5\nvolume_change 20\n"),
        "pbc_npt_defaults": PBC.format(cp="on", extra="max_volume_displ 30.0") + BASE,
        "pbc_minimal": "[PBC]\n\n" + BASE,
        "no_optional_sections": drop(drop(drop(drop(BASE, "cut-offs"), "sphere"), "solvent"), "intervals")
        .replace("trajectory                run.dcd\n", "").replace("energy                    run.en\n", ""),
        "old_water_section_and_obsolete_keys": BASE.replace("[solvent]", "[water]\nradius 15.5\ncenter 0 0 0\npack 3.1\nmodel SPC")
        .replace("[sphere]", "[sphere]\ncenter 0 0 0\nradius 20")
        .replace("[files]", "[files]\nwater spc.top"),
        "solvent_morse_and_born": BASE.replace("polarization_force        20.0",
                                               "polarization_force 20.0\ncharge_correction on\nmorse_depth 2.5\nmorse_width 1.5"),
        "polarisation_spelling": BASE.replace("polarization ", "polarisation ").replace("polarization_force", "polarisation_force"),
        "polarization_off": BASE.replace("polarization              on", "polarization off"),
        "no_initial_temperature_with_restart": BASE.replace("initial_temperature       298.0\n", "")
        .replace("[files]", "[files]\nrestart start.re"),
        "restraint_file_and_force_rms": BASE.replace("[files]", "[files]\nrestraint rstr.re").replace("[MD]", "[MD]\nforce_rms on"),
        "lambdas_multiline": section(BASE, "lambdas", "0.25\n0.75\n"),
        "lambdas_three": section(BASE, "lambdas", "0.2 0.3 0.5\n"),
        "no_lambdas_with_fep": drop(BASE, "lambdas"),
        "trajectory_mask": section(BASE, "trajectory_atoms", "") if "[trajectory_atoms]" in BASE
        else BASE + "\n[trajectory_atoms]\nnot excluded\n1 20\n",
        "trajectory_mask_overflow": BASE + "\n[trajectory_atoms]\n" + "".join(f"{k} {k}\n" for k in range(1, 25)),
        # Q main's [MD] excluded_thermostat (separate default, none, frozen, legacy).
        "excluded_thermostat_none": BASE.replace("[MD]", "[MD]\nexcluded_thermostat none"),
        "excluded_thermostat_frozen_upper": BASE.replace("[MD]", "[MD]\nexcluded_thermostat FROZEN"),
        "excluded_thermostat_legacy": BASE.replace("[MD]", "[MD]\nexcluded_thermostat Legacy"),
        "excluded_thermostat_separate_long": BASE.replace("[MD]", "[MD]\nexcluded_thermostat separate_and_more_than_16"),
        "reject_excluded_thermostat_bad": BASE.replace("[MD]", "[MD]\nexcluded_thermostat berendsen"),
        # Q main's energy minimisation keys (T8.1).
        "minimize_defaults": BASE.replace("[MD]", "[MD]\nminimize on"),
        "minimize_values": BASE.replace("[MD]", "[MD]\nminimize ON\nmax_minimize_steps 250\n"
                                        "minimize_tolerance 0.05\nminimize_step_size 2.5D-3"),
        "minimize_off_with_values": BASE.replace("[MD]", "[MD]\nminimize off\nmax_minimize_steps 250"),
        "minimize_bad_value": BASE.replace("[MD]", "[MD]\nminimize maybe"),
        "minimize_bad_numbers": BASE.replace("[MD]", "[MD]\nminimize on\nmax_minimize_steps lots\n"
                                             "minimize_tolerance tiny"),
        # Q main's [lambda_scaling] (non-equilibrium switching, T8.1).
        "lambda_scaling_empty": BASE + "\n[lambda_scaling]\n",
        "lambda_scaling_linear": BASE + "\n[lambda_scaling]\nscaling_parameter linear\n",
        "lambda_scaling_sigmoid_l": BASE + "\n[lambda_scaling]\nscaling_parameter sigmoidal\nL_sigmoid 12.5\n",
        "lambda_scaling_upper": BASE + "\n[LAMBDA_SCALING]\nSCALING_PARAMETER Sigmoidal\nl_sigmoid 4\n",
        "lambda_scaling_bad_l": BASE + "\n[lambda_scaling]\nL_sigmoid steep\n",
        "lambda_scaling_first": "[lambda_scaling]\nscaling_parameter linear\n\n" + BASE,
        "case_quirks": BASE.replace("steps                     100", "STEPS 50\nsteps 100")
        .replace("[cut-offs]", "[CUT-OFFS]").replace("topology                  system.top", "TOPOLOGY system.top")
        .replace("shake_solvent             on", "shake_solvent ON"),
        "comments": BASE.replace("steps                     100", "steps 100 ! trailing comment\n# full comment\n* star comment")
        .replace("stepsize                  1.0", "stepsize 1.0 #spaced"),
        "reject_glued_hash": BASE.replace("stepsize                  1.0", "stepsize 1.0#glued"),
        "sequence_restraint_short": section(BASE, "sequence_restraints", "1 10 5.0 0\n"),
        "tabs_and_d_exponents": BASE.replace("temperature               298.0", "temperature\t2.98D2")
        .replace("shell_radius              15", "shell_radius\t1.5e1"),
        "reject_no_md_keys": BASE.replace("steps                     100\n", ""),
        "reject_bad_shake": BASE.replace("shake_solvent             on", "shake_solvent maybe"),
        "reject_zero_temperature": BASE.replace("temperature               298.0", "temperature 0"),
        "reject_tau_below_dt": BASE.replace("bath_coupling             100", "bath_coupling 0.5"),
        "reject_lrf_cutoff_small": BASE.replace("lrf                       99", "lrf 5"),
        "reject_born_without_polarization": BASE.replace("polarization              on", "polarization off\ncharge_correction on"),
        "reject_no_files": drop(BASE, "files"),
        "reject_no_topology": BASE.replace("topology                  system.top\n", ""),
        "reject_no_final": BASE.replace("final                     final.re\n", ""),
        "reject_restart_needed": BASE.replace("initial_temperature       298.0\n", ""),
        "reject_energy_without_file": BASE.replace("energy                    run.en\n", ""),
        "reject_trajectory_without_interval": BASE.replace("trajectory                100\n", ""),
        "reject_lambdas_without_fep": BASE.replace("fep                       system.fep\n", ""),
        "reject_bad_lambda": section(BASE, "lambdas", "0.5 half\n"),
        "reject_bad_atom_restraint": section(BASE, "atom_restraints", "5 1.0 2.0\n"),
        "reject_bad_distance_restraint": section(BASE, "distance_restraints", "1 2 x\n"),
        "reject_bad_angle_restraint": section(BASE, "angle_restraints", "1 2 3\n"),
        "reject_bad_wall_restraint": section(BASE, "wall_restraints", "1 100 25.0\n"),
        "reject_npt_without_displacement": PBC.format(cp="on", extra="") + BASE,
        "reject_rigid_box_center_value": PBC.format(cp="off", extra="").replace("rigid_box_center          on",
                                                                               "rigid_box_center yes") + BASE,
        "reject_negative_shell_radius": BASE.replace("shell_radius              15", "shell_radius -1"),
        "reject_legacy_format": "20 1.0\n300.0 100.0 112 300.0\n1 25 99.0 99.0 99.0 99.0\n0\n",
    }
    return sorted(out.items())
