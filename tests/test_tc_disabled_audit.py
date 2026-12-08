"""Pinned pre-TC implementation versus current disabled paths, in fresh processes.

Baseline modules are loaded read-only from Git into memory. No checkout,
worktree mutation, training or dataset evaluation occurs.
"""
import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
BASELINE = '3ea543408fc958f44eab1e0bd92bc97ab017034a'
PROBE = r'''
import importlib.abc, importlib.util, json, pathlib, subprocess, sys
root=pathlib.Path.cwd()
revision=sys.argv[1]
files=['ode_pc.py','validation.py','train_ode_cifar.py','ode_inference.py',
       'TorchDiffEqPack/odesolver/base.py','TorchDiffEqPack/odesolver/adaptive_grid_solver.py',
       'TorchDiffEqPack/odesolver/fixed_grid_solver.py','TorchDiffEqPack/odesolver/ode_solver.py']
mapping={p[:-3].replace('/','.'):p for p in files}
if revision != 'current':
    class Loader(importlib.abc.MetaPathFinder,importlib.abc.Loader):
        def find_spec(self,fullname,path=None,target=None):
            if fullname in mapping:
                return importlib.util.spec_from_file_location(fullname,root/mapping[fullname],loader=self)
        def create_module(self,spec): return None
        def exec_module(self,module):
            path=mapping[module.__name__]
            source=subprocess.check_output(['git','show',revision+':'+path],text=True)
            exec(compile(source,str(root/path),'exec'),module.__dict__)
    sys.meta_path.insert(0,Loader())
sys.path.insert(0,str(root/'tests'))
import torch
from test_tc_legacy_regression import CASES,capture
result={'models':{},'solvers':{}}
for case,noisy in [(c,False) for c in CASES]+[('toggle',True),('toggle_qat',True),('pulse',True)]:
    key=case+('_noisy' if noisy else '')
    result['models'][key]=capture(case,noisy)
    if revision=='current':
        assert result['models'][key]==capture(case,noisy,tc_flag=False),key
from TorchDiffEqPack.odesolver import odesolve
for two in (False,True):
    for method in ('euler','dopri5'):
        for regenerate in (False,True):
            torch.manual_seed(711)
            class RHS(torch.nn.Module):
                def __init__(self):
                    super().__init__();self.scale=torch.nn.Parameter(torch.tensor(.2))
                def forward(self,t,y):
                    if two:return tuple(self.scale*v for v in y)
                    return self.scale*y
            rhs=RHS()
            x=torch.tensor([.1,.2],requires_grad=True)
            initial=(x,x*.5) if two else x
            options=dict(method=method,t0=0.,t1=1.,h=.2,t_eval=[1.],
                eps=(.01,.02) if two else .01,noise_type='addi',regenerate_graph=regenerate)
            out=odesolve(rhs,initial,options)
            tensors=out if isinstance(out,tuple) else (out,)
            grads=torch.autograd.grad(sum(v.square().sum() for v in tensors),(x,rhs.scale))
            result['solvers'][str((two,method,regenerate))]=[v.detach().flatten().tolist() for v in (*tensors,*grads)]
from train_ode_cifar import get_args
from ode_inference import parse_args
sys.argv=['inspection']
result['train_defaults']=vars(get_args())
sys.argv=['inspection','--model_dir','./inspection','--model_name','inspection']
result['eval_defaults']=vars(parse_args())
import test_toggle_unitless_measured_pullback as pullback
result['pullback']={}
for name in sorted(n for n in vars(pullback) if n.startswith('test_')):
    try:
        getattr(pullback,name)();result['pullback'][name]='pass'
    except Exception as error:
        result['pullback'][name]=type(error).__name__
print('AUDIT_JSON '+json.dumps(result,default=str))
'''


class TCDisabledAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = []
        for revision in (BASELINE,'current'):
            run = subprocess.run([sys.executable,'-c',PROBE,revision],cwd=ROOT,
                env=dict(os.environ,OMP_NUM_THREADS='1'),text=True,capture_output=True,timeout=90)
            if run.returncode:
                raise AssertionError(run.stderr[-6000:])
            cls.results.append(json.loads(next(line[len('AUDIT_JSON '):]
                for line in run.stdout.splitlines() if line.startswith('AUDIT_JSON '))))

    def test_seeded_outputs_match_and_qat_weight_gradients_are_close(self):
        old,new = self.results
        self.assertEqual(set(old['models']), set(new['models']))
        for case, old_fields in old['models'].items():
            self.assertEqual(
                set(old_fields), set(new['models'][case]), case)
            for field, expected in old_fields.items():
                actual = new['models'][case][field]
                if field not in ('ff_grad', 'fb_grad'):
                    self.assertEqual(expected, actual, case+':'+field)
                    continue
                self.assertEqual(len(expected), len(actual), case+':'+field)
                for old_value, new_value in zip(expected, actual):
                    self.assertTrue(
                        math.isclose(old_value, new_value,
                                     rel_tol=5e-7, abs_tol=5e-8),
                        f'{case}:{field}: {old_value} != {new_value}')
        self.assertEqual(old['solvers'],new['solvers'])

    def test_existing_cli_defaults_and_pullback_regressions(self):
        old,new = self.results
        for stage in ('train_defaults','eval_defaults'):
            for key,value in old[stage].items():
                if stage == 'eval_defaults' and key == 'ts_scale':
                    # Intentional CLI default: one requested step is one step.
                    self.assertEqual(value, 10)
                    self.assertEqual(new[stage][key], 1)
                    continue
                self.assertEqual(value,new[stage][key],stage+':'+key)
            self.assertFalse(new[stage]['tc_nonidealities'])
        self.assertEqual(old['pullback'],new['pullback'])
        self.assertEqual([k for k,v in new['pullback'].items() if v!='pass'],[])

    def test_toggle_class_bodies_only_have_reviewed_fixes(self):
        previous = subprocess.check_output(['git','show',BASELINE+':ode_pc.py'],cwd=ROOT,text=True)
        # Keep the original baseline and allow only these exact, reviewed fixes.
        # Comparing the full class ASTs below still catches any other change,
        # including removal of the guard or broadening the expansion condition.
        fixes = [
            # Opt-in averaged-toggle correction: only add the preparation cache
            # and guarded fast path; the literal OFF/fallback body is unchanged.
            ('        self._nonlinear_R_training_curve_indices = {}\n',
             '        self._nonlinear_R_training_curve_indices = {}\n'
             '        self._toggle_nonlinear_R_prepared = {}\n'),
            ('    def reset_nonlinear_R_variation(self):\n'
             '        self._nonlinear_R_training_curve_indices.clear()\n',
             '    def reset_nonlinear_R_variation(self):\n'
             '        self._nonlinear_R_training_curve_indices.clear()\n'
             '        # CNN/TC subclasses reuse this method without calling this constructor.\n'
             "        if hasattr(self, '_toggle_nonlinear_R_prepared'):\n"
             '            self._toggle_nonlinear_R_prepared.clear()\n'),
            ('        length = int(package["lengths"][curve_index].item())\n',
             "        if getattr(self, '_fuse_toggle_nonlinear_R_input', False):\n"
             '            from tc_shared_correction import toggle_empirical_correction\n'
             '            corrected = toggle_empirical_correction(\n'
             '                source, package, curve_index, self._toggle_nonlinear_R_prepared)\n'
             '            if corrected is not None:\n'
             '                return corrected\n'
             '        # Literal original arithmetic: OFF path and every unsupported fallback.\n'
             '        length = int(package["lengths"][curve_index].item())\n'),
            # Already-committed corner coupling restricts the two empirical
            # draws only when its coordinator supplies an active corner.
            ('        if not self._nonlinear_R_training_curve_indices:\n'
             '            n_curves = int(package["v_grid"].shape[0])',
             '        if not self._nonlinear_R_training_curve_indices:\n'
             '            allowed = None\n'
             '            sampler = package.get("ft_corner_coupled_sampler")\n'
             '            if sampler is not None:\n'
             '                allowed = sampler.allowed_indices(\n'
             '                    package["ft_corner_curve_indices"])\n'
             '            n_curves = (\n'
             '                int(package["v_grid"].shape[0])\n'
             '                if allowed is None else len(allowed))'),
            ('                generator=self._nonlinear_R_training_generator(ref))[:2].tolist()',
             '                generator=self._nonlinear_R_training_generator(ref))[:2]\n'
             '            if allowed is not None:\n'
             '                allowed = torch.as_tensor(\n'
             '                    allowed, dtype=torch.long, device=ref.device)\n'
             '                pair = allowed.index_select(0, pair)\n'
             '            pair = pair.tolist()'),
            ("level_sum = coupler_level_sum.to(device=state.device, dtype=state.dtype)",
             "level_sum = coupler_level_sum.to(device=state.device, dtype=state.dtype).clamp_min(0.0)"),
            ("    def run_z_stage(self, y_hold, z, T_z):\n"
             "        # get the number of quantization levels",
             "    def run_z_stage(self, y_hold, z, T_z):\n"
             "        if getattr(self, \"_pulse_unrolling\", False) and isinstance(self.FBconv, nn.Conv2d):\n"
             "            self.FBconv(y_hold)\n"
             "        # get the number of quantization levels"),
            ("    def run_y_stage(self, y, h_hold, T_y):\n"
             "        num_slices = self._num_slices(\"y\")",
             "    def run_y_stage(self, y, h_hold, T_y):\n"
             "        if getattr(self, \"_pulse_unrolling\", False) and isinstance(self.FFconv, nn.Conv2d):\n"
             "            self.FFconv(h_hold)\n"
             "        num_slices = self._num_slices(\"y\")"),
            ("        self.beta_c = self.beta * self.k / self.R\n"
             "        self.inp_scale = self.q if self.is_first else 1\n"
             "        self.out_scale = self.q if self.is_last else 1\n\n"
             "        self.time_scaler = self.R * self.C / self.alpha",
             "        self.beta_c = self.beta * self.k / self.R\n"
             "        self.inp_scale = self.q if self.is_first else 1\n"
             "        self.out_scale = (self.q if self.is_last and\n"
             "                          not getattr(self, \"physical_head_output\", False) else 1)\n\n"
             "        self.time_scaler = self.R * self.C / self.alpha"),
            ("        if self.toggle_fast_path and constant_rhs is not None:\n",
             "        current_limit = getattr(self, '_rhs_current_limits', {}).get(stage)\n"
             "        if hasattr(self, '_rhs_current_limits') and current_limit is None:\n"
             "            raise RuntimeError('Missing current limit for executed stage: ' + stage)\n"
             "        if current_limit is not None:\n"
             "            if self.training or not self.toggle_fast_path or constant_rhs is None:\n"
             "                raise ValueError('Current clamp requires evaluation with constant pulse-slice RHS.')\n"
             "            summing_delta = (self._brownian_increment(state, duration, stage)\n"
             "                             if self.enable_summing_current_noise else None)\n"
             "            coupler_delta = (self._coupler_brownian_increment(\n"
             "                state, duration, stage, active_coupler_count)\n"
             "                if self.enable_coupler_noise else None)\n"
             "            updated = current_limit.apply(\n"
             "                self, state, duration, constant_rhs, summing_delta, coupler_delta)\n"
             "            return self.project_state(updated)\n"
             "        if self.toggle_fast_path and constant_rhs is not None:\n"),
            # Opt-in pulse trajectory observation: allow only the reviewed
            # recording helpers/calls. Keep comparing the complete class ASTs
            # so changing a guard, update, RNG call or recorded value still fails.
            ('        for _ in range(n_cycles):\n'
             '            if self.reset_z:\n'
             '                z = torch.zeros_like(z)\n',
             '        for cycle in range(n_cycles):\n'
             '            if self.reset_z:\n'
             '                z = torch.zeros_like(z)\n'
             "                if cycle and getattr(self, '_record_pulse_traj', False):\n"
             '                    self._record_pulse_state(y, z)\n'),
            ('        z = self.init_z(y)\n'
             '        cycle_params = self.resolve_cycle_params(y)\n'
             '        y = self._run_cycles(y, z, cycle_params)\n'
             '        return self._finish_forward(y)\n',
             '        z = self.init_z(y)\n'
             "        if getattr(self, '_record_pulse_traj', False):\n"
             '            self._start_pulse_recording(y, z)\n'
             '        cycle_params = self.resolve_cycle_params(y)\n'
             '        y = self._run_cycles(y, z, cycle_params)\n'
             "        if getattr(self, '_record_pulse_traj', False):\n"
             '            self._finish_pulse_recording()\n'
             '        return self._finish_forward(y)\n'),
            ('class TogglePulseFFFB(ToggleAveragedPhysicalFFFB):\n'
             '    supports_post_quant_mismatch = False\n',
             'class TogglePulseFFFB(ToggleAveragedPhysicalFFFB):\n'
             '    supports_post_quant_mismatch = False\n\n'
             '    def _start_pulse_recording(self, y, z):\n'
             '        self._pulse_record_states = ([], [])\n'
             '        self._pulse_record_times = []\n'
             '        self._pulse_record_time = 0.0\n'
             '        self._record_pulse_state(y, z)\n\n'
             '    def _record_pulse_state(self, y, z, duration=0.0):\n'
             '        self._pulse_record_time += float(duration)\n'
             '        self._pulse_record_times.append(self._pulse_record_time)\n'
             '        for records, value in zip(self._pulse_record_states, (y, z)):\n'
             '            records.append(value.detach().reshape(value.shape[0], -1).cpu().clone())\n\n'
             '    def _finish_pulse_recording(self):\n'
             '        self._last_full_traj = tuple(\n'
             '            torch.stack(records).numpy() for records in self._pulse_record_states)\n'
             '        self._last_full_steps = np.asarray(self._pulse_record_times)\n'
             '        del self._pulse_record_states, self._pulse_record_times\n'),
            ('                active_coupler_count=active_coupler_count)\n'
             '        return z\n',
             '                active_coupler_count=active_coupler_count)\n'
             "            if getattr(self, '_record_pulse_traj', False):\n"
             '                self._record_pulse_state(y_hold, z, dt)\n'
             '        return z\n'),
            ('                active_coupler_count=active_coupler_count)\n'
             '        return y\n',
             '                active_coupler_count=active_coupler_count)\n'
             "            if getattr(self, '_record_pulse_traj', False):\n"
             '                self._record_pulse_state(y, self._pulse_record_z, dt)\n'
             '        return y\n'),
            ('        T_z, T_y = cycle_params\n'
             '        z = self.run_z_stage(y, z, T_z)\n'
             '        h = self.act_fn(z)\n'
             '        y = self.run_y_stage(y, h, T_y)\n'
             '        return y, z\n',
             '        T_z, T_y = cycle_params\n'
             '        z = self.run_z_stage(y, z, T_z)\n'
             '        h = self.act_fn(z)\n'
             "        if getattr(self, '_record_pulse_traj', False):\n"
             '            self._pulse_record_z = z\n'
             '        y = self.run_y_stage(y, h, T_y)\n'
             "        if getattr(self, '_record_pulse_traj', False):\n"
             '            del self._pulse_record_z\n'
             '        return y, z\n'),
        ]
        for old, new in fixes:
            self.assertEqual(previous.count(old), 1, "Pinned baseline changed: " + old)
            previous = previous.replace(old, new, 1)
        # The committed rail-bound option affects the static/dynamic methods
        # of both one-state wrappers. Allow exactly these four guarded branches.
        old = ('            if isinstance(self.ode_block, '
               '(ToggleODEXInitFFFB, TogglePulseODEXInitFFFB, TogglePulseBlkXInitFFFB)):')
        new = ('            if self.relu6_bound_mode == "rail":\n'
               '                upper = self.v_dd\n'
               '            elif isinstance(self.ode_block, '
               '(ToggleODEXInitFFFB, TogglePulseODEXInitFFFB, TogglePulseBlkXInitFFFB)):')
        self.assertEqual(previous.count(old), 4, 'Pinned rail-bound branches changed')
        previous = previous.replace(old, new)
        # Keep auditing every Toggle class, allowing only the exact rail-aware
        # replacements. Fixed-mode numerical/gradient parity is checked below
        # and in test_tc_dense_training, including native ReLUX variants.
        previous = '\n'.join(ast.get_source_segment(previous, node)
            for node in ast.parse(previous).body
            if isinstance(node, ast.ClassDef) and node.name.startswith('Toggle'))
        rail_fixes = [
            ('v_dd = self.v_dd', 'v_dd = effective_rail(self.v_dd)', 1),
            ('upper = self.v_dd', 'upper = None', 8),
            ('upper = min(6 * self.q, self.v_dd)', 'upper = 6 * self.q', 8),
            ('self.ode_block.act_fn = ReLUX(upper)',
             'self.ode_block.act_fn = RailReLUX(self.v_dd, upper)', 2),
            ('self.ode_block.act_fn.set_scale(upper)',
             'self._set_rail_relu_scale(upper)', 2),
            ('bound = min(self.q, self.v_dd)', 'bound = self.q', 4),
            ('self.ode_block.act_fn = nn.Hardtanh(min_val=-bound, max_val=bound)',
             'self.ode_block.act_fn = RailHardtanh(self.v_dd, cap=bound)', 4),
        ]
        for old, new, count in rail_fixes:
            self.assertEqual(previous.count(old), count, 'Reviewed rail sites changed: ' + old)
            previous = previous.replace(old, new)
        def classes(source):
            return {node.name:ast.dump(node,include_attributes=False)
                    for node in ast.parse(source).body
                    if isinstance(node,ast.ClassDef) and node.name.startswith('Toggle')}
        self.assertEqual(classes(previous),classes((ROOT/'ode_pc.py').read_text()))


if __name__=='__main__': unittest.main()
